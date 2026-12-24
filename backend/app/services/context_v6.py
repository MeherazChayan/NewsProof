"""V6. Findings may combine quotes, and a blind second check of the whole claim decides what stands."""
import re
from datetime import date, timedelta
from typing import Literal

from app.services import claude_provider, context_v3 as base, context_v4, context_v5 as v5, grounding, researcher
from app.services.collective import evaluate, similar
from app.services.decision import label

SUPPORTED, CONTRADICTED, CONFLICTING, INSUFFICIENT = v5.VERDICTS
BASES = ("stated", "combined", "fabricated", "allegation", "unreliable", "silence")
SETTLING = ("stated", "combined", "fabricated")
RELATIONS = {"establishes": 1, "rules out": -1, "not settled": 0}
OUTCOMES = {"true": 1, "false": -1, "not settled": 0}
MAX_PARTS = 3

PLAN_TASK = f"""List the facts that must hold for this ONE assertion to be true, at most {MAX_PARTS}.
Use one part unless the assertion makes separate factual points. Keep every name, quantity, date and qualifier.
Write each part as a full statement in the assertion's own language. State only what the assertion itself states.
Never add background facts, restatements, or parts about wording, tone or who is making the assertion.
A title or description used only to name someone is not a part.
Only when the assertion is itself about what someone said, wrote or posted is that saying a part.
anchors: entities, quantities, dates, locations and conditions relevant to matching the assertion.
questions: short neutral verification questions about these parts in the original language.
Return JSON with components, anchors and questions. Do not answer any questions."""

VERDICT_TASK = """Decide what the numbered passages show about the claim. Use only the passages, never prior knowledge.
The claim was made on claim_date. Judge whether it was true then, as an ordinary careful reader would understand it.
Read now, current, this year and similar words from that date. Something that changed later does not refute the claim.
Judge the point the claim makes. A slip that does not affect that point, such as an out-of-date title, does not make it false.
Something reported within a few days of claim_date counts as true at that date, even if it changed soon after.
If the claim is about one particular event or person, only passages about that one count. A similar case elsewhere is silence.
If the claim says something happened and passages show it had not yet happened by claim_date, it is ruled out.
Passages marked late appeared well after the claim. Use them only for lasting facts or for the same event.
components: the parts of the claim. Judge each as part of the whole claim.
findings: one per part and direction that the passages address.
direction: 1 if the quotes together establish the part, -1 if they state something that cannot be true together with it.
Rounding is fine where the claim is approximate or rounds a stated figure. A different figure, person or place for the same
event and period rules the part out. A figure for another period or place does not.
quotes: one or more exact contiguous extracts, each with its source number. Several quotes may settle a part together.
basis: stated if one passage states it, including an answer or finding that the part is true or false.
combined if it follows directly from the quotes taken together, with no outside assumption.
fabricated if a passage says outright that this story began as satire, a hoax or an invention. Direction is then -1.
allegation if it is only repeated rumor or an unverified assertion, including the claim maker's own words.
unreliable if the passage is itself satire, parody, an anonymous post, or publicity from a party with an interest.
silence if nothing addresses the part, or a passage only reports a lack of evidence.
verdict: Supported if every part is established. Contradicted if at least one part is ruled out.
Conflicting Evidence if separate credible passages establish and rule out the same part. Insufficient Evidence otherwise.
Missing proof is never a contradiction. reason: one short clause. Return findings: [] if no passage is relevant."""

REVIEW_TASK = """Check a claim against extracts from published pages, using nothing else.
The claim was made on claim_date. Judge whether it was true then, as an ordinary careful reader would understand it.
Judge the point the claim makes. A slip that does not affect that point, such as an out-of-date title, does not make it false.
Something reported within a few days of claim_date counts as true at that date, even if it changed soon after.
If the claim is about one particular event or person, extracts about a similar case are not settled.
Rounding is fine where the claim is approximate or rounds a stated figure.
An extract answers its question when one is given.
items: for each, reason first in one clause, then relation. establishes if the extracts together show the statement is true.
rules out if they state something that cannot be true together with it, a finding that it is false, or that the story began as
satire, a hoax or an invention. not settled if they are silent, vague, about another event or period, or only repeat a rumor.
A report that no evidence was found is not settled.
whole: the same judgement for the entire claim. true only if everything the claim states is shown. false if a necessary point is
shown to be wrong. not settled otherwise. Return one item per id."""

VERDICT_SCHEMA = base.obj(
    findings=base.array(base.obj(component=base.INTEGER, reason=base.STRING, basis=v5.choice(BASES), direction=base.INTEGER,
                                 quotes=base.array(base.obj(source=base.INTEGER, quote=base.STRING)))),
    verdict=v5.choice(v5.VERDICTS))
REVIEW_SCHEMA = base.obj(
    items=base.array(base.obj(id=base.INTEGER, reason=base.STRING, relation=v5.choice(RELATIONS))),
    whole_reason=base.STRING, whole=v5.choice(OUTCOMES))


class Quote(v5.Strict):
    source: int
    quote: str


class Finding(v5.Strict):
    component: int
    reason: str
    basis: Literal["stated", "combined", "fabricated", "allegation", "unreliable", "silence"]
    direction: Literal[-1, 0, 1]
    quotes: list[Quote]


class Output(v5.Strict):
    findings: list[Finding]
    verdict: Literal["Supported", "Contradicted", "Conflicting Evidence", "Insufficient Evidence"]


class ReviewItem(v5.Strict):
    id: int
    reason: str
    relation: Literal["establishes", "rules out", "not settled"]


class Review(v5.Strict):
    items: list[ReviewItem]
    whole_reason: str
    whole: Literal["true", "false", "not settled"]


def late(source, made, grace=30):
    day = v5.published(source)
    return bool(made and day and day > date.fromisoformat(made) + timedelta(days=grace))


def locate(source, quote):
    """Offsets of a quote. In an annotated answer, words from the question alone are not evidence."""
    body = source["passage"]
    span = grounding.locate(body, quote)
    if source["kind"] != "reference":
        return span
    answer = body.find("\n") + 1
    if span and span[1] <= answer:
        found = grounding.locate(body[answer:], quote)
        return (found[0] + answer, found[1] + answer) if found else None
    return span


def ground(finding, components, sources):
    """Keep quotes that exist. Record why a finding cannot count, and what the second check should look at."""
    quotes, lost = [], 0
    for q in finding.quotes:
        span = q.source in range(len(sources)) and locate(sources[q.source], q.quote)
        if not span:
            lost += 1
            continue
        source = sources[q.source]
        quotes.append(dict(source=q.source, start=span[0], end=span[1], quote=source["passage"][slice(*span)],
                           context=grounding.sentence(source["passage"], *span)))
    out = dict(component=finding.component, direction=finding.direction, basis=finding.basis, reason=finding.reason,
               statement=components[finding.component], quotes=quotes, lost_quotes=lost, flags=[], rejection="")
    if not finding.direction or finding.basis == "silence":
        out["rejection"] = "Neutral"
    elif not quotes:
        out["rejection"] = "Quote not found in passage"
    elif finding.basis == "fabricated" and finding.direction != -1:
        out["rejection"] = "A fabricated story cannot support the claim"
    if not out["rejection"] and finding.direction == 1:
        near = "\n".join(t for q in quotes for t in (sources[q["source"]].get("title") or "", q["context"]))
        if grounding.missing_values(out["statement"], near):
            out["flags"].append("Quantity or date not in the quotes")
    return out


def settles(finding, sources):
    """Search excerpts, rumor and unreliable pages never settle a part."""
    return (not finding["rejection"] and finding["basis"] in SETTLING
            and any(v5.readable(sources[q["source"]]) for q in finding["quotes"]))


def opposed(findings, sources):
    """Genuine conflict needs opposite findings on one part from different, unlike pages."""
    def pages(f):
        return [sources[q["source"]] for q in f["quotes"]]
    return any(a["component"] == b["component"] and a["direction"] == 1 and b["direction"] == -1
               and any(x["url"] != y["url"] and not similar(x["passage"], y["passage"]) for x in pages(a) for y in pages(b))
               for a in findings for b in findings)


def rules(count, sources, findings, verdict, whole):
    """Candidate decision rules over the same signals."""
    ok = [f for f in findings if settles(f, sources)]
    held = {f["component"] for f in ok if f["direction"] == 1 and f.get("review") == 1}
    out = {f["component"] for f in ok if f["direction"] == -1 and f.get("review") == -1}
    if opposed([f for f in ok if f.get("review") == f["direction"]], sources):
        return dict.fromkeys(("parts", "whole", "both"), CONFLICTING)
    parts = CONTRADICTED if out else SUPPORTED if len(held) == count else INSUFFICIENT
    proposed = {SUPPORTED: 1, CONTRADICTED: -1}.get(verdict, 0)
    backed = any(f["direction"] == proposed for f in ok)
    agreed = verdict if proposed and proposed == whole and backed else INSUFFICIENT
    return dict(parts=parts, whole=agreed, both=agreed if agreed == parts else INSUFFICIENT)


class Session(v5.Session):
    """With Claude, a researcher gathers evidence. Other providers use the V5 page reader."""
    def __init__(self, usage, settings=None):
        super().__init__(usage, settings)
        cfg = self.settings
        self.remaining.update(model=3 * researcher.TURNS, search=2 * (cfg.v6_searches + cfg.v6_challenge_searches))

    def plans(self, text, context="", direct=False):
        # A claim is judged as of today unless the caller knows when it was made.
        return [dict(p, claim_date=date.today().isoformat()) for p in super().plans(text, context, direct)]

    def permit(self, url, text):
        """Whether a result may be shown or opened. The evaluation replaces this with its own blocking."""
        return self.settings.v4_fact_checks or not context_v4.fact_check(url if "://" in url else "https://" + url)

    def model(self, stage, task, data, schema, validate):
        if stage == "plan":
            def checked(raw):
                if len(raw["components"]) > MAX_PARTS:
                    raise ValueError("Too many parts")
                return validate(raw)
            return super().model(stage, PLAN_TASK, data, schema, checked)
        return super().model(stage, task, data, schema, validate)

    def second(self, plan, sources, findings):
        """Blind check. The proposed directions and verdict are withheld."""
        def extract(q):
            source = sources[q["source"]]
            body = source["passage"]
            asked = {"question": body.partition("\n")[0]} if source["kind"] == "reference" else {}
            return dict(title=source.get("title") or "", published=source.get("published") or "", **asked, text=q["context"])

        def validate(raw):
            out = Review.model_validate(raw)
            if sorted(i.id for i in out.items) != list(range(len(findings))):
                raise ValueError("Review items do not match")
            return out
        data = dict(claim=plan["text"], claim_date=plan.get("claim_date") or "",
                    items=[dict(id=i, statement=f["statement"], extracts=[extract(q) for q in f["quotes"]])
                           for i, f in enumerate(findings)])
        out = self.model("review", REVIEW_TASK, data, REVIEW_SCHEMA, validate)
        for item in out.items:
            findings[item.id].update(review=RELATIONS[item.relation], review_reason=item.reason)
        return OUTCOMES[out.whole], out.whole_reason

    def assess(self, plan, sources):
        components, made = plan["components"], plan.get("claim_date")
        if not sources:
            return evaluate(components, [], [])

        def validate(raw):
            out = Output.model_validate(raw)
            if any(f.component not in range(len(components)) for f in out.findings):
                raise ValueError("Unknown part")
            return out
        data = dict(claim=plan["text"], claim_date=made or "", english=plan.get("english") or "",
                    context=plan.get("context") or "", components=[dict(component=i, text=c) for i, c in enumerate(components)],
                    passages=[dict(source=i, title=s.get("title") or "", published=s.get("published") or "",
                                   late=late(s, made), url=s["url"], passage=s["passage"]) for i, s in enumerate(sources)])
        output = self.model("verdict", VERDICT_TASK, data, VERDICT_SCHEMA, validate)
        findings = [ground(f, components, sources) for f in output.findings]
        usable = [f for f in findings if settles(f, sources)]
        whole, why = 0, ""
        if usable:
            whole, why = self.second(plan, sources, usable)
        options = rules(len(components), sources, findings, output.verdict, whole)
        final = options["both"]
        for f in usable:
            if f["review"] != f["direction"]:
                f["rejection"] = "Second check disagreed"
        accepted = [f for f in findings if not f["rejection"]]
        levels = {d: int(any(f["direction"] == d for f in accepted)) for d in (1, -1)}
        if final in (SUPPORTED, CONFLICTING):
            levels[1] = 2
        if final in (CONTRADICTED, CONFLICTING):
            levels[-1] = 2
        assert label(levels[1], levels[-1]) == final
        held = {f["component"] for f in accepted if f["direction"] == 1 and f.get("review") == 1}
        ruled = {f["component"] for f in accepted if f["direction"] == -1 and f.get("review") == -1}
        return dict(S_plus=levels[1], S_minus=levels[-1], label=final, architecture="V6", chains=[], duplicates_removed=[],
                    missing_support=[] if final == SUPPORTED else [c for i, c in enumerate(components) if i not in held],
                    disproved=[components[i] for i in sorted(ruled)],
                    unresolved=final == INSUFFICIENT and bool(accepted), evidence=display(sources, findings),
                    model_verdict=output.verdict, second_check=whole, second_reason=why, rules=options, findings=findings)

    def research(self, plan, searches, pages, exclude, finding=None):
        def permit(url, text):
            return not (exclude and same(url, exclude)) and self.permit(url, text)
        key = self.model_key(plan["text"], plan.get("claim_date") or "", plan["components"], finding or "", searches, pages,
                             exclude or "", researcher.TASK, researcher.CHALLENGE, self.scope)
        sources, steps = self.cached("research", key, lambda: researcher.investigate(
            self, plan, searches, pages, permit, finding))
        return sources, steps

    scope = ""  # names the blocking in force, so cached evidence is never shared between settings

    def compare(self, plan, exclude=None, reference=None):
        cfg = self.settings
        if reference is not None or cfg.assessment_url != claude_provider.URL:
            result = super().compare(plan, exclude, reference)["V5"]
            return {"V6": {**result, "architecture": "V6"}}
        sources, steps = self.research(plan, cfg.v6_searches, cfg.v6_pages, exclude)
        result = self.assess(plan, sources)
        first = result["label"]
        if first in (SUPPORTED, CONTRADICTED) and cfg.v6_challenge_searches:
            # A verdict stands only if a search for the opposite does not change it.
            against, more = self.research(plan, cfg.v6_challenge_searches, cfg.v6_challenge_pages, exclude,
                                          "The claim appears to be " + ("true" if first == SUPPORTED else "false"))
            steps = steps + [dict(challenge=len(against)), *more]
            known = {(s["url"], s["passage"]) for s in sources}
            fresh = [s for s in against if (s["url"], s["passage"]) not in known]
            if fresh:
                sources = sources + fresh
                result = self.assess(plan, sources)
                if result["label"] in (SUPPORTED, CONTRADICTED) and result["label"] != first:
                    result = withhold(result)
        queries = [s["search"] for s in steps if "search" in s]
        return {"V6": dict(result, label_before_challenge=first, steps=steps, queries=queries, limitations=list(self.notes))}


def same(a, b):
    a, b = (re.sub(r"^(https?://)?(www\.)?", "", x.split("?")[0]).rstrip("/").lower() for x in (a, b))
    return a == b


def withhold(result):
    """The two readings point in opposite directions, so neither is given."""
    return dict(result, label=INSUFFICIENT, S_plus=min(result["S_plus"], 1), S_minus=min(result["S_minus"], 1), unresolved=True)


def display(sources, findings):
    """One row per passage and direction, in the shape the report already uses."""
    rows = []
    for i, source in enumerate(sources):
        answers = [{**{k: f[k] for k in ("component", "direction", "basis", "reason", "statement", "flags", "rejection")},
                    **q, "answer": f["reason"]} for f in findings for q in f["quotes"] if q["source"] == i]
        kept = {a["direction"] for a in answers if not a["rejection"]}
        for direction in sorted(kept, reverse=True) or [0]:
            rows.append({**source, "origin": source["url"], "item_id": i, "direction": direction, "reasons": {},
                         "answers": [a for a in answers if a["rejection"] or a["direction"] == direction]})
    return rows
