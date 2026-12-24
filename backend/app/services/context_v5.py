"""V4 retrieval with one grounded verdict call. Code derives the verdict from checked citations."""
from datetime import date, timedelta
from typing import Literal

from dateutil import parser as dates

from pydantic import BaseModel, ConfigDict

from app.services import context_v3 as base, context_v4, grounding
from app.services.collective import evaluate, similar
from app.services.decision import label
from app.services.retrieval_v3 import tokens
from app.services.retrieval_v5 import retrieve

VERDICTS = ("Supported", "Contradicted", "Conflicting Evidence", "Insufficient Evidence")
BASES = ("direct", "inference", "allegation", "unreliable", "silence")
RELATIONS = {"establishes": 1, "rules out": -1, "different event or period": 0, "does not say": 0}

VERDICT_TASK = """Decide whether the numbered passages settle the claim. Use only the passages, never prior knowledge.
The components are the necessary parts of the claim. Judge them as parts of the whole claim, not in isolation.
verdict: Supported if the passages establish every component. Contradicted if they rule out at least one component.
Conflicting Evidence if separate credible passages establish and rule out the same point.
Insufficient Evidence otherwise. Missing proof is never a contradiction, however doubtful the claim seems.
citations: one per (source, component) pair that matters. source and component are the given zero-based integers.
quote: copy one contiguous extract from that passage exactly, long enough to show subject, polarity, date and quantity.
direction: 1 if the quote establishes the component, -1 if it states a fact that cannot be true together with it.
A different date, quantity, person or place for the same event rules a component out. A figure for another period does not.
basis: direct if the passage itself states the fact, including a finding that a claim is false or, when the component is
about what someone said, a report of those words. allegation if it only repeats a rumor or an unverified assertion.
inference if a further step is needed. unreliable for satire, parody or anonymous posts.
silence if the passage does not mention the point, gives no evidence for it, or concerns another event or period.
reason: one short clause. Return citations: [] if no passage is relevant."""

DATE_TASK = """
The claim was made on claim_date. Read words such as now, current, this year and past five years from that date.
Judge whether the claim was true then. A passage about a clearly earlier or later situation is silence, not a refutation,
unless it states a lasting fact or describes the same event."""

REVIEW_TASK = """For each numbered item compare the statement with the extract, using nothing else.
The claim shows which event the statement is about. Match subject, event, place, date, quantity, unit and polarity.
reason: first state in one clause what the extract says about the statement.
relation: establishes if the extract states it. rules out if the extract states a fact about the same event and period
that cannot be true together with it, including a different date or quantity, or a finding that it is false.
different event or period if the extract concerns something else. does not say if it is silent, vague or only an allegation.
Return one entry per id."""


def published(source):
    """Publication day, or None when the page gives no usable date."""
    try:
        return dates.parse(str(source.get("published") or ""), default=dates.parse("2000-01-01")).date()
    except (ValueError, OverflowError):
        return None


def in_time(sources, made, grace=30):
    """Drop pages published well after the claim. Undated pages stay, and the model is told the claim date."""
    limit = made + timedelta(days=grace)
    return [s for s in sources if not (day := published(s)) or day <= limit]


def choice(options):
    return {"type": "string", "enum": list(options)}


VERDICT_SCHEMA = base.obj(
    citations=base.array(base.obj(source=base.INTEGER, component=base.INTEGER, direction=base.INTEGER,
                                  basis=choice(BASES), quote=base.STRING, reason=base.STRING)),
    verdict=choice(VERDICTS))
REVIEW_SCHEMA = base.obj(items=base.array(base.obj(id=base.INTEGER, reason=base.STRING, relation=choice(RELATIONS))))


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Citation(Strict):
    source: int
    component: int
    direction: Literal[-1, 0, 1]
    basis: Literal["direct", "inference", "allegation", "unreliable", "silence"]
    quote: str
    reason: str


class Output(Strict):
    citations: list[Citation]
    verdict: Literal["Supported", "Contradicted", "Conflicting Evidence", "Insufficient Evidence"]


class Review(Strict):
    id: int
    reason: str
    relation: Literal["establishes", "rules out", "different event or period", "does not say"]


def check(plan, source, citation):
    """Locate the quote and record why it is accepted, rejected or sent for review."""
    body, shift = source["passage"], 0
    if source["kind"] == "reference":
        shift = body.find("\n") + 1  # the annotation question is not evidence
        body = body[shift:]
    out = dict(**citation.model_dump(), start=None, end=None, context="", flags=[], rejection="",
               statement=plan["components"][citation.component], answer=citation.reason)
    span = grounding.locate(body, citation.quote)
    if not span:
        return {**out, "rejection": "Quote not found in passage"}
    out.update(quote=body[slice(*span)], start=span[0]+shift, end=span[1]+shift,
               context=grounding.sentence(body, *span))
    if not citation.direction:
        return {**out, "rejection": "Neutral"}
    component, near = out["statement"], out["context"]
    wide = "\n".join([source.get("title") or "", body])
    claim = " ".join([component, plan["text"], plan.get("english") or ""])
    if base.bangla(component) == base.bangla(body) and not tokens(claim) & tokens(wide):
        return {**out, "rejection": "No term shared with the claim"}
    if citation.direction == 1:
        if grounding.missing_values(component, wide):
            return {**out, "rejection": "Missing quantity, unit or date"}
        if grounding.missing_values(component, near):
            out["flags"].append("Quantity or date taken from surrounding text")
        if grounding.negated(component) != grounding.negated(near):
            out["flags"].append("Polarity differs from the claim")
    else:
        claimed, stated = grounding.years(component), grounding.years(near)
        figures = {n for n in grounding.values(component, words=False) if not isinstance(n, tuple)} - claimed
        if claimed and stated and not claimed & grounding.years(wide) and figures:
            # A 2023 total says nothing about a 2018 total. A different year for one event still can.
            return {**out, "rejection": "Figure for another period"}
        if claimed - stated:
            out["flags"].append("Different or missing reference year")
        if figures and grounding.approximate(near):
            out["flags"].append("Approximate figure")
    return out


def readable(source):
    return source["kind"] in ("page", "reference")


def decide(components, sources, cited):
    """Every component needs settled support. One settled refutation contradicts.
    Direct citations settle a component. An inference does only once the second check confirms it."""
    required = set(range(len(components)))
    valid = [c for c in cited if not c["rejection"]]
    strong = [c for c in valid if readable(sources[c["source"]])
              and (c["basis"] == "direct" or c["basis"] == "inference" and c.get("review"))]
    held = {c["component"] for c in strong if c["direction"] == 1}
    refuted = {c["component"] for c in strong if c["direction"] == -1}

    def level(direction, settled):
        return 2 if settled else int(any(c["direction"] == direction for c in valid))
    plus, minus = level(1, held == required), level(-1, bool(refuted))
    if plus == minus == 2:
        # A genuine conflict needs opposing passages from different pages.
        pairs = [(sources[a["source"]], sources[b["source"]]) for a in strong for b in strong
                 if a["direction"] == 1 and b["direction"] == -1 and a["component"] == b["component"]]
        if not any(a["url"] != b["url"] and not similar(a["passage"], b["passage"]) for a, b in pairs):
            plus = minus = 1
    return dict(S_plus=plus, S_minus=minus, label=label(plus, minus),
                missing_support=[components[i] for i in sorted(required - held)],
                disproved=[components[i] for i in sorted(refuted)],
                unresolved=bool(plus and minus and min(plus, minus) < 2)), strong


class Session(context_v4.Session):
    rerank_budget = "rerank"  # a spent ranking quota must not stop the verdict model

    def __init__(self, usage, settings=None):
        super().__init__(usage, settings)
        self.attempts_left = self.settings.v5_page_attempts
        self.remaining["rerank"] = 3

    def retrieve(self, *args, **kwargs):
        return retrieve(self, *args, **kwargs)

    def model(self, stage, task, data, schema, validate):
        """As V3, but a retry tells the model what was wrong. Invalid output is never cached."""
        problem = []

        def request():
            extra = (" Your previous response was rejected: " + problem[-1] +
                     ". Return complete valid JSON and keep text short.") if problem else ""
            try:
                raw = base.v2.completion(task + extra, data, self.usage, schema)
                validate(raw)
                return raw
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                problem.append(type(exc).__name__)
                raise
        key = self.model_key(task, data, schema)
        return validate(self.cached("model", key, lambda: self.call("model", stage, request)))

    def review(self, claim, cited):
        """Second opinion on located quotes. The proposed direction is withheld."""
        def validate(raw):
            items = [Review.model_validate(r) for r in raw["items"]]
            if sorted(r.id for r in items) != list(range(len(cited))):
                raise ValueError("Review items do not match")
            return {r.id: r for r in items}
        data = dict(claim=claim, items=[dict(id=i, statement=c["statement"], extract=c["context"], title=c["title"])
                           for i, c in enumerate(cited)])
        for i, r in self.model("review", REVIEW_TASK, data, REVIEW_SCHEMA, validate).items():
            cited[i]["review"] = r.model_dump()
            if RELATIONS[r.relation] != cited[i]["direction"]:
                cited[i]["rejection"] = "Second check disagreed"

    def assess(self, plan, sources):
        components = plan["components"]
        made = plan.get("claim_date")
        if made:
            kept = in_time(sources, date.fromisoformat(made))
            if len(kept) < len(sources):
                self.notes.append(f"{len(sources) - len(kept)} passages published after the claim not used")
            sources = kept
        if not sources:
            return evaluate(components, [], [])
        data = dict(**({"claim_date": made} if made else {}), claim=plan["text"], english=plan.get("english") or "", context=plan.get("context") or "",
                    components=[dict(component=i, text=c) for i, c in enumerate(components)],
                    passages=[dict(source=i, title=s.get("title") or "", published=s.get("published") or "",
                                   url=s["url"], passage=s["passage"]) for i, s in enumerate(sources)])
        output = self.model("verdict", VERDICT_TASK + (DATE_TASK if made else ""), data, VERDICT_SCHEMA, Output.model_validate)
        cited, invalid = [], []
        for c in output.citations:
            if c.source not in range(len(sources)) or c.component not in range(len(components)):
                invalid.append(dict(**c.model_dump(), rejection="Unknown passage or component"))
                continue
            found = check(plan, sources[c.source], c)
            found["title"] = sources[c.source].get("title") or ""
            if not any(all(found[k] == p[k] for k in ("source", "component", "direction", "quote")) for p in cited):
                cited.append(found)
        result, strong = decide(components, sources, cited)
        sides = {(c["component"], c["direction"]) for c in strong}
        why = sorted({f for c in strong for f in c["flags"]})
        if result["label"] != output.verdict:
            why.append("Model verdict differs from the cited evidence")
        if any((i, 1) in sides and (i, -1) in sides for i in range(len(components))):
            why.append("Passages disagree")
        first = result["label"]
        # Only evidence able to change the verdict is worth a second call.
        pool = list(strong)
        if result["label"] != output.verdict != "Insufficient Evidence":
            pool += [c for c in cited if c["basis"] == "inference" and not c["rejection"] and readable(sources[c["source"]])]
        if why and pool:
            self.review(plan["text"] + (f" (claim made on {made})" if made else ""), pool)
            result, _ = decide(components, sources, cited)
        else:
            why = []
        evidence = []
        for i, source in enumerate(sources):
            answers = [c for c in cited if c["source"] == i]
            kept = {c["direction"] for c in answers if not c["rejection"]}
            for direction in sorted(kept, reverse=True) or [0]:
                evidence.append({**source, "origin": source["url"], "item_id": i, "direction": direction, "reasons": {},
                                 "answers": [c for c in answers if c["rejection"] or c["direction"] == direction]})
        return dict(result, architecture="V5", chains=[], duplicates_removed=[], evidence=evidence,
                    model_verdict=output.verdict, first_label=first, invalid_citations=invalid, review_reasons=why)

    def compare(self, plan, exclude=None, reference=None):
        result = super().compare(plan, exclude, reference)["V4"]
        return {"V5": {**result, "architecture": "V5"}}
