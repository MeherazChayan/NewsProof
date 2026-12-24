"""Question-directed retrieval and independent, quote-bound component checks."""
from collections import Counter, defaultdict
from copy import deepcopy
from math import log
import re
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict

from app.services import context_v3 as base
from app.services.collective import evaluate, similar
from app.services.retrieval_v3 import retrieve, tokens

FACT_CHECKS = ("politifact.com", "snopes.com", "factcheck.afp.com", "factcheck.org",
               "rumorscanner.com", "fact-watch.org", "boombd.com")

ANSWER_TASK = """Answer the verification questions from numbered passages only.
Return answers, one per relevant (source, component, question) triple. Copy the exact integer identifiers. Use zero-based source,
component and question indices. Provide a short factual answer in the claim language
and an exact contiguous quote from the passage, preserving context and negation.
Set direction 1 if the quote entails that component, -1 if it rules it out, 0 otherwise.
Match subject, event, geography, date, attribution, units, comparisons and polarity.
A reported allegation does not establish the underlying fact. Absence is neutral.
Omit unrelated pairs. Return answers: [] if none."""
ANSWER_SCHEMA = base.obj(answers=base.array(base.obj(
    source=base.INTEGER, component=base.INTEGER, question=base.INTEGER,
    direction=base.INTEGER, answer=base.STRING, quote=base.STRING)))


class Answer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    source: int
    component: int
    question: int
    direction: int
    answer: str
    quote: str


def fact_check(url):
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in FACT_CHECKS)


def bm25(sources, plan):
    """Interleave per-question BM25 ranks to avoid starving smaller components."""
    docs = [Counter(re.findall(r"[\w\u0980-\u09ff]+", s["passage"].casefold())) for s in sources]
    df = Counter(term for doc in docs for term in doc)
    lengths = [sum(doc.values()) for doc in docs]
    avg = max(1, sum(lengths) / len(docs))
    scores = Counter()
    for query in dict.fromkeys([plan["text"], plan["english"], *plan["questions"], *plan["components"]]):
        terms = sorted(tokens(query))
        if not terms:
            continue
        def score(i):
            norm = 1.2 * (.25 + .75 * lengths[i] / avg)
            return sum(log((len(docs)+1)/(df[t]+.5)) * docs[i][t]*2.2/(docs[i][t]+norm)
                       for t in terms if t in docs[i])
        for rank, i in enumerate(sorted(range(len(docs)), key=score, reverse=True)):
            if not score(i):
                break
            scores[i] += 1 / (10 + rank)
    return sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)


def check_quote(component, source, answer):
    body = source["passage"]
    if source["kind"] == "reference":
        body = body.partition("\n")[2]
    quote = answer.quote.strip()
    if not quote or not any(quote in part for part in body.split("\n[\u2026]\n")) or not answer.answer.strip():
        return "Missing verbatim evidence"
    if not answer.direction:
        return "Neutral"
    # Missing numbers veto affirmative matches only. A different figure may refute.
    values = set(base.numbers(quote))
    required = set(base.numbers(component))
    if answer.direction == 1 and not required <= values:
        return "Missing quantity or date"
    if answer.direction == 1 and "%" in component and not re.search(r"%|percent|শতাংশ", quote, re.I):
        return "Missing percentage unit"
    years = {n for n in required if re.fullmatch(r"(?:19|20)\d\d", n)}
    if years and not years <= values and re.search(r"\b(?:in|during|as of)\s+\d{4}\b", component, re.I):
        return "Unmatched reference year"
    if not values.issuperset(base.numbers(answer.answer)):
        return "Answer contains unquoted numbers"
    return ""


class Session(base.Session):
    rerank_budget = "model"

    def retrieve(self, *args, **kwargs):
        return retrieve(self, *args, **kwargs)

    def rerank(self, plan, pool):
        cfg = self.settings
        if not cfg.cohere_api_key or not cfg.v4_rerank_model:
            self.notes.append("Semantic reranking disabled. Using BM25.")
            return pool
        body = dict(model=cfg.v4_rerank_model, query="\n".join(
            [plan["text"], plan["english"], *plan["questions"]])[:1800],
            documents=[s["passage"] for s in pool])

        def request():
            response = httpx.post("https://api.cohere.com/v2/rerank", json=body,
                                  headers={"Authorization": "Bearer " + cfg.cohere_api_key}, timeout=20)
            response.raise_for_status()
            order = [r["index"] for r in response.json()["results"]]
            if sorted(order) != list(range(len(pool))):
                raise ValueError("Invalid reranking order")
            return order
        try:
            order = self.cached("rerank", body, lambda: self.call(self.rerank_budget, "rerank", request))
        except (httpx.HTTPError, ValueError, KeyError, TypeError, base.v2.Unavailable) as exc:
            self.note("BM25 fallback", exc)
            return pool
        return [pool[i] for i in order]

    def select(self, sources, plan, limit):
        if not sources:
            return []
        pool, counts = [], Counter()
        for i in bm25(sources, plan):
            url = sources[i]["url"]
            if counts[url] < 4:
                pool.append(sources[i])
                counts[url] += 1
            if len(pool) >= 32:
                break
        grouped = defaultdict(list)
        for source in self.rerank(plan, pool):
            group = grouped[source["url"]]
            if not any("\n[\u2026]\n" in s["passage"] for s in group) and len(group) < 2 and all(not similar(source["passage"], s["passage"]) for s in group):
                group.append(source)
        # Keep passages from one page together so they never count as independent sources.
        chosen = []
        for group in grouped.values():
            passage = "\n[…]\n".join(s["passage"] for s in group)
            if not any(similar(passage, s["passage"]) for s in chosen):
                chosen.append({**group[0], "passage": passage})
            if len(chosen) == limit:
                break
        return chosen

    def assess(self, plan, sources):
        components = plan["components"]
        if not sources:
            return evaluate(components, [], [])
        def validate(raw):
            answers = [Answer.model_validate(a) for a in raw["answers"]]
            for a in answers:
                if (a.source not in range(len(sources)) or a.component not in range(len(components))
                        or a.question not in range(len(plan["questions"])) or a.direction not in (-1, 0, 1)):
                    raise ValueError("Invalid answer binding")
            return list({(a.source,a.component,a.question,a.quote,a.direction):a for a in answers}.values())
        data = dict(claim=plan["text"],
                    components=[dict(component=i, text=c) for i,c in enumerate(components)],
                    questions=[dict(question=i, text=q) for i,q in enumerate(plan["questions"])],
                    passages=[dict(source=i, passage=s["passage"]) for i, s in enumerate(sources)])
        answers = self.model("answers", ANSWER_TASK, data, ANSWER_SCHEMA, validate)
        # The second call sees original passages, never proposed answers or directions.
        items, _ = self.judge(plan, sources)
        allowed = defaultdict(set)
        for a in answers:
            source = sources[a.source]
            reason = check_quote(components[a.component], source, a)
            item = items[a.source]
            indices = item.establishes if a.direction == 1 else item.disproves
            if not reason and (item.direction != a.direction or a.component not in indices):
                reason = "Independent assessment did not confirm"
            if not reason:
                allowed[a.source].add(a.component)
            source.setdefault("answers", []).append(dict(**a.model_dump(), rejection=reason))
        for i, item in enumerate(items):
            changes = {k: sorted(set(getattr(item, k)) & allowed[i]) for k in ("establishes", "disproves")}
            if item.direction and not allowed[i]:
                changes.update(direction=0, D=0, reasons={**item.reasons,
                               "grounding": "No quoted answer confirmed by both checks."})
            items[i] = item.model_copy(update=changes)
        return evaluate(components, items, sources)

    def compare(self, plan, exclude=None, reference=None):
        queries = []
        cfg = self.settings
        allowed = None if cfg.v4_fact_checks else lambda url: not fact_check(url)
        if reference is not None:
            if not reference:
                raise base.v2.Unavailable("No annotated evidence")
            sources = deepcopy(reference)
        else:
            primary = plan["en_support"] or plan["support"]
            candidates = [plan["support"], plan["en_support"], plan["challenge"], plan["en_challenge"],
                          *plan["questions"][1:2], primary + " official records statistics"]
            if cfg.v4_fact_checks:
                sites = FACT_CHECKS[4:] if base.bangla(plan["text"]) else FACT_CHECKS[:4]
                candidates.insert(4, plan["support"] + " " + " OR ".join("site:"+d for d in sites))
            budget = self.remaining["search"]
            reserve = int(cfg.v3_followup and budget > 2 and self.pages_left > 3)
            queries = list(dict.fromkeys(q for q in candidates if q))[:budget-reserve]
            self.pages_left -= reserve * 2
            try:
                sources = self.retrieve(plan, queries, exclude, selector=self.select, allowed=allowed)
            finally:
                self.pages_left += reserve * 2
        result = self.assess(plan, deepcopy(sources))
        if (reference is None and cfg.v3_followup and self.pages_left and self.remaining["search"]
                and self.remaining["model"] >= 4 and (result["unresolved"] or
                     (result["missing_support"] and result["S_minus"] < 2))):
            missing = result["missing_support"] or [plan["text"]]
            query = missing[0] + (" প্রমাণ" if base.bangla(missing[0]) else " original records")
            if query not in queries:
                queries.append(query)
                try:
                    fresh = self.retrieve(plan, [query], exclude, selector=self.select, allowed=allowed)
                    if fresh and any(s["url"] not in {p["url"] for p in sources} for s in fresh):
                        combined = self.select(sources + fresh, plan, cfg.v3_passages)
                        result = self.assess(plan, combined)
                except (RuntimeError, base.v2.Unavailable, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                    self.note("optional follow-up", exc)
        result.update(architecture="V4", queries=queries, limitations=list(self.notes))
        return {"V4": result}
