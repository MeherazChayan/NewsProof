"""Paired verdict evaluation on frozen evidence. Run from backend/.

split   choose unseen claims by source ID (writes IDs and labels only)
freeze  plan and retrieve once per claim, without fact-check pages or the annotation article
gold    use the annotators' evidence instead of retrieval, to find the ceiling of the verdict step (diagnostic only)
run     assess the same frozen evidence with V4 and V5
sweep   compare Claude models and effort levels for V5 on the same evidence, under a spending cap
score   metrics, per-claim results, changed verdicts and a citation audit sheet

freeze, run and sweep call paid or quota-limited providers. Both resume where they stopped.
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import time
from datetime import date
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import sqrt
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx

from app.config import get_settings
from app.services import claude_provider, context_v4, context_v5, context_v6
from app.services.retrieval_v3 import tokens
from evaluate import AMBIGUOUS, LABELS, MAP, normalized, ratio

ARMS = ("V4", "V5", "V5 first call", "V5 unchecked model verdict")
OTHER_CHECKERS = ("fullfact.org", "leadstories.com", "altnews.in", "boomlive.in", "africacheck.org", "checkyourfact.com",
                  "truthorfiction.com", "vishvasnews.com", "newschecker.in", "factly.in", "logicallyfacts.com",
                  "newsmobile.in", "thequint.com", "dubawa.org", "pesacheck.org", "hoax-slayer.net", "verafiles.org", "factcrescendo.com", "newslit.org")
# Papers about these datasets quote the claims with their verdicts.
DATASET_PAPERS = ("arxiv.org", "aclanthology.org", "huggingface.co", "openreview.net")
LEAK = re.compile(r"fact[- ]?check|debunk|pants on fire|our ruling|we rate|rated (?:false|true|mostly)|"
                  r"claim is (?:false|true|misleading)|ফ্যাক্ট ?চেক", re.I)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fields, extrasaction="ignore")
        out.writeheader()
        out.writerows(rows)


def read_jsonl(path):
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding="utf8").splitlines() if x] if path.exists() else []


def unwrap(url):
    """Original address of an archived page, without scheme, www or query."""
    url = unquote(url or "")
    inner = re.search(r"https?://.*?(https?://.+)", url)
    part = urlsplit(inner[1] if inner else url)
    return re.sub(r"^www\.", "", (part.hostname or "").lower()) + part.path.rstrip("/").lower()


def blocked(url, article):
    address = unwrap(url)
    host = address.partition("/")[0]
    return (bool(article) and address == unwrap(article)
            or context_v4.fact_check("https://" + address)
            or any(host == d or host.endswith("." + d) for d in OTHER_CHECKERS + DATASET_PAPERS)
            or bool(re.search(r"fact-?_?check|pesa-?check|/verify[/-]", address)))


def off_limits(url, text, article, others=False):
    """Pages no scored run may see. others=True still allows fact-checks by organisations other than the source.
    text is given only when the full address is hidden, so the site and wording have to decide."""
    host = unwrap(url if "://" in url else "https://" + url).partition("/")[0]
    if text and article and host == unwrap(article).partition("/")[0]:
        return True
    if others:
        address = unwrap(url if "://" in url else "https://" + url)
        return bool(article) and address == unwrap(article) or any(host == d or host.endswith("." + d) for d in DATASET_PAPERS)
    return blocked(url if "://" in url else "https://" + url, article) or bool(LEAK.search(text))


# --- split -------------------------------------------------------------------
def near(a, b):
    return bool(a and b) and len(a & b) / len(a | b) >= .8


def split(rows, seen_ids, per_label, seed):
    """Drop seen sources, claims sharing their fact-check article, and near-duplicates."""
    text = [r for r in rows if r["content_type"] == "Text" and len(r["input_text"].strip()) >= 10]
    used = [r for r in rows if r["source_record_id"] in seen_ids]
    known = {normalized(r["reference_claim"] or r["input_text"]) for r in used}
    known_words = [tokens(k) for k in known]
    articles = {unwrap(r["factcheck_reference_url"]) for r in used}
    random.Random(seed).shuffle(text)
    chosen, dropped = [], Counter()
    count = Counter()
    for r in text:
        name = r["source_label"]
        if count[name] >= per_label:
            continue
        claim = normalized(r["input_text"])
        words, article = tokens(claim), unwrap(r["factcheck_reference_url"])
        reason = ("seen source" if r["source_record_id"] in seen_ids else "duplicate" if claim in known else
                  "shared article" if article in articles else
                  "near duplicate" if any(near(words, k) for k in known_words) else "")
        if reason:
            dropped[reason] += 1
            continue
        known.add(claim)
        known_words.append(words)
        articles.add(article)
        count[name] += 1
        chosen.append(r)
    return chosen, dropped


def make_split(args):
    from free_sample import sample
    import free_sample
    import live_pilot
    free_sample.DATA = live_pilot.dataset = args.master
    rows = read_csv(args.master)
    seen = {r["source_record_id"] for r in sample()} | {r["source_record_id"] for r in live_pilot.sample()}
    by_record = {r["record_id"]: r["source_record_id"] for r in rows}
    extra = {r.get("source_record_id") or by_record[r["record_id"]] for path in args.exclude for r in read_csv(path)}
    seen |= extra
    pool = rows
    if args.development:
        # Claims already used in development. Only the --exclude files count as seen.
        used_before, seen = seen, {i for i in seen if i in extra}
        pool = [r for r in rows if r["source_record_id"] in used_before and r["source_label"] != AMBIGUOUS
                or r["source_record_id"] in seen]
    chosen, dropped = split(pool, seen, args.per_label, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "split.csv"
    if target.exists():
        raise SystemExit(f"{target} exists. A frozen split is never overwritten.")
    write_csv(target, [dict(r, conflict_review="") for r in chosen],
              ["record_id", "source_record_id", "source_split", "source_label", "conflict_review"])
    manifest = dict(master_sha256=hashlib.sha256(args.master.read_bytes()).hexdigest(), seed=args.seed,
                    per_label=args.per_label, seen_sources=len(seen), extra_exclusions=[p.name for p in args.exclude],
                    dropped=dropped, chosen=Counter(r["source_label"] for r in chosen),
                    prevalence=Counter(r["source_label"] for r in rows if r["content_type"] == "Text"),
                    split_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2))


# --- live stages -------------------------------------------------------------
def quota(session, exc):
    """A spent quota stops the run. It is not a system failure on this claim."""
    if session.stopped or str(exc) in ("provider_limit_reached", "provider_auth_failed", "provider_not_configured"):
        raise SystemExit(f"Provider stopped ({exc}). Completed claims are saved. Run the same command to resume.")


def settings_for(calls=12):
    return get_settings().model_copy(update=dict(v4_fact_checks=False, v3_followup=False, v3_model_calls=calls))


class Freezer(context_v4.Session):
    """V4 retrieval only. Follow-up search is off because it depends on the verdict under test."""
    article = ""
    captured = ()

    def search(self, query):
        found = super().search(query)
        return dict(found, results=[r for r in found["results"] if not blocked(r["url"], self.article)])

    def assess(self, plan, sources):
        self.captured = [s for s in sources if not blocked(s["url"], self.article)]
        return dict(unresolved=False, missing_support=[], S_minus=2)


class FreezerV5(Freezer, context_v5.Session):
    retrieve = context_v5.Session.retrieve

    def compare(self, plan):
        return context_v4.Session.compare(self, plan)


class LiveV6(context_v6.Session):
    """The full V6 pipeline under the evaluation's blocking."""
    article, others = "", False

    @property
    def scope(self):
        return f"{self.article} {self.others}"

    def permit(self, url, text):
        return not off_limits(url, text, self.article, self.others)


class LiveV6Others(LiveV6):
    others = True


def used(usage):
    """Requests the work needs, counting cache hits as the calls they replaced."""
    model = sum(u.get("service") == "model" and u.get("stage") != "rerank" or u.get("cache") == "model" for u in usage)
    tokens = [u.get("tokens") or {} for u in usage]
    tokens = [t.get("tokens", t) for t in tokens]  # Cohere nests its counts
    return dict(input_tokens=sum(t.get("input_tokens") or 0 for t in tokens),
                cache_write=sum(t.get("cache_creation_input_tokens") or 0 for t in tokens),
                cache_read=sum(t.get("cache_read_input_tokens") or 0 for t in tokens),
                output_tokens=sum(t.get("output_tokens") or 0 for t in tokens),
                model_calls=model, cached=sum(u.get("cache") == "model" for u in usage),
                rerank=sum(u.get("stage") == "rerank" or u.get("cache") == "rerank" for u in usage),
                searches=sum(u.get("service") == "search" or u.get("cache") == "search" for u in usage))


def claim_day(row):
    """ISO date of the claim, or None. The master file uses day-month-year."""
    try:
        d, m, y = map(int, row["claim_date"].split("-"))
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def freeze_one(row, plan, retrieval):
    session = (FreezerV5 if retrieval == "v5" else Freezer)([], settings_for())
    session.article = row["factcheck_reference_url"]
    out = dict(record_id=row["record_id"], plan=plan, sources=[], error=None)
    try:
        out["plan"] = dict(plan or session.plans(row["input_text"], direct=True)[0], claim_date=claim_day(row))
        session.compare(out["plan"])
        out["sources"] = list(session.captured)
    except Exception as exc:
        quota(session, exc)
        out["error"] = f"{type(exc).__name__} {str(exc)[:200]}"
    out.update(notes=session.notes, usage=used(session.usage),
               leak_flags=[i for i, s in enumerate(out["sources"])
                           if LEAK.search(s["passage"] + " " + (s.get("title") or ""))])
    return out


def gold_sources(record):
    """Annotators' answers as reference passages. The label, justification and unanswered questions are left out."""
    out = []
    for q in record["questions"]:
        for a in q["answers"]:
            text = " ".join(x.strip() for x in (a.get("answer"), a.get("boolean_explanation")) if x and x.strip())
            if text and a.get("answer_type") != "Unanswerable" and "no answer could be found" not in text.lower():
                out.append(dict(kind="reference", url=a.get("source_url") or "", title="", published=None,
                                passage=q["question"].replace("\n", " ").strip() + "\n" + text))
    return out


def gold(args):
    """Never a scored result. The annotators found this evidence knowing the answer."""
    master = {r["record_id"]: r for r in read_csv(args.master)}
    plans = {r["record_id"]: r["plan"] for r in read_jsonl(args.plans)}
    annotated = {split: json.loads((args.annotations / f"averitec_{split}.json").read_text(encoding="utf8"))
                 for split in ("train", "dev")}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "evidence.jsonl").open("w", encoding="utf8") as f:
        for pick in read_csv(args.claims):
            row = master[pick["record_id"]]
            record = annotated["train" if row["source_split"] == "train" else "dev"][int(row["source_row"]) - 1]  # rows count from 1
            if normalized(record["claim"]) != normalized(row["reference_claim"]):
                raise SystemExit(f"Annotations do not line up at {row['record_id']}")
            print(json.dumps(dict(record_id=row["record_id"], plan=dict(plans[row["record_id"]], claim_date=claim_day(row)),
                                  sources=gold_sources(record), error=None, leak_flags=[]), ensure_ascii=False), file=f)


def halves(rows, seed=2026):
    """Two halves with equal label counts: a for choosing rules, b for confirming them."""
    out = {}
    for name in sorted({r["source_label"] for r in rows}):
        ids = sorted(r["record_id"] for r in rows if r["source_label"] == name)
        random.Random(seed).shuffle(ids)
        out.update({i: "ab"[n % 2] for n, i in enumerate(ids)})
    return out


def replan(args):
    """Split the same claims again with the V6 instructions. Evidence is unchanged."""
    def one(item):
        session = context_v6.Session([], settings_for())
        plan = session.plans(item["plan"]["text"], direct=True)[0]
        return dict(item, plan=dict(plan, claim_date=claim_day(master[item["record_id"]])))
    master = {r["record_id"]: r for r in read_csv(args.master)}
    args.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        items = list(pool.map(one, read_jsonl(args.evidence)))
    with (args.out / "evidence.jsonl").open("w", encoding="utf8") as f:
        for item in items:
            print(json.dumps(item, ensure_ascii=False), file=f)


BLIND_TASK = """No evidence is supplied. From general knowledge alone, say whether the claim was true when it was made.
Supported if true, Contradicted if false, Insufficient Evidence if you cannot tell."""


class Blind(context_v5.Session):
    """Baseline without evidence. Shows what the model may remember of a public dataset."""
    def assess(self, plan, sources):
        def validate(raw):
            if raw["verdict"] not in LABELS:
                raise ValueError("Unknown verdict")
            return raw
        out = self.model("verdict", BLIND_TASK, dict(claim=plan["text"], claim_date=plan.get("claim_date") or ""),
                         context_v5.base.obj(verdict=context_v5.choice(LABELS)), validate)
        return dict(label=out["verdict"], model_verdict=out["verdict"], evidence=[])


def freeze(args):
    master = {r["record_id"]: r for r in read_csv(args.master)}
    done = {r["record_id"] for r in read_jsonl(args.out / "evidence.jsonl")}
    picks = read_csv(args.claims or args.out / "split.csv")[:args.limit]
    plans = {r["record_id"]: r["plan"] for r in read_jsonl(args.plans)} if args.plans else {}
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [p["record_id"] for p in picks if p["record_id"] not in done]
    with ThreadPoolExecutor(args.workers) as pool, (args.out / "evidence.jsonl").open("a", encoding="utf8") as f:
        pending = [pool.submit(freeze_one, master[i], plans.get(i), args.retrieval) for i in todo]
        try:
            for n, future in enumerate(as_completed(pending), 1):
                out = future.result()
                print(json.dumps(out, ensure_ascii=False), file=f, flush=True)
                print(f"{n}/{len(todo)} {out['record_id']} {len(out['sources'])} passages {out['error'] or ''}", flush=True)
        except SystemExit:
            pool.shutdown(cancel_futures=True)
            raise


def run_one(item, arm, kind):
    session = kind([], settings_for())
    result, error, start = {}, item["error"], time.perf_counter()
    if not error:
        try:
            # Empty retrieval is a real outcome, so both arms see the same empty evidence.
            if item.get("live"):
                session.article = item["article"]
                result = session.compare(item["plan"])[arm]
            else:
                result = (session.compare(item["plan"], reference=item["sources"])[arm] if item["sources"]
                          else session.assess(item["plan"], []))
        except Exception as exc:
            quota(session, exc)
            error = f"{type(exc).__name__} {str(exc)[:200]}"
    return dict(record_id=item["record_id"], arm=arm, error=error, result=result, notes=session.notes,
                usage=used(session.usage), seconds=round(time.perf_counter() - start, 2))


def run(args):
    path = args.out / "runs.jsonl"
    done = {(r["record_id"], r["arm"]) for r in read_jsonl(path)}
    jobs = [(item, arm, kind) for item in read_jsonl(args.evidence or args.out / "evidence.jsonl")
            for arm, kind in (("V4", context_v4.Session), ("V5", context_v5.Session))
            if (item["record_id"], arm) not in done and arm in args.arms]
    # Requests stay spaced by V3_MIN_INTERVAL across workers.
    with ThreadPoolExecutor(args.workers) as pool, path.open("a", encoding="utf8") as f:
        pending = [pool.submit(run_one, *job) for job in jobs]
        try:
            for n, future in enumerate(as_completed(pending), 1):
                out = future.result()
                print(json.dumps(out, ensure_ascii=False), file=f, flush=True)
                print(f"{n}/{len(jobs)} {out['arm']} {out['record_id']} {out['result'].get('label') or out['error']}", flush=True)
        except SystemExit:
            pool.shutdown(cancel_futures=True)
            raise


# --- cost and accuracy sweep ------------------------------------------------
# US dollars per million input and output tokens, from the Claude pricing page, December 2026.
# Cache writes cost 1.25 times the input price. The third figure is the cache read price.
PRICES = {"claude-haiku-5-5": (.1, .5, .01), "claude-sonnet-5-6": (2, 10, .1), "claude-opus-5-6": (4, 20, .2)}
SWEEP = ("claude-haiku-5-5:medium", "claude-haiku-5-5:high", "claude-sonnet-5-6:low", "claude-sonnet-5-6:medium",
         "claude-opus-5-6:low", "claude-opus-5-6:medium")


def dollars(model, usage):
    a, b, read = PRICES[model]
    return (usage["input_tokens"] * a + usage["output_tokens"] * b + usage.get("cache_write", 0) * a * 1.25
            + usage.get("cache_read", 0) * read) / 1e6


def cheapest_good(rows, slack=1):
    """Cheapest setting within `slack` correct answers of the best, with no more wrong decisive verdicts than it."""
    best = max(rows, key=lambda r: (r["correct"], -r["wrong_decisive"], -r["usd"]))
    good = [r for r in rows if r["correct"] >= best["correct"] - slack and r["wrong_decisive"] <= best["wrong_decisive"]]
    return min(good, key=lambda r: r["usd"])


def search_credits():
    """Searches left on the Serper account."""
    response = httpx.get("https://google.serper.dev/account", headers={"X-API-KEY": get_settings().serper_api_key}, timeout=15)
    response.raise_for_status()
    return response.json()["balance"]


def sweep(args):
    path = args.out / "sweep.jsonl"
    args.out.mkdir(parents=True, exist_ok=True)
    pack = read_jsonl(args.evidence or args.out / "evidence.jsonl")
    kind = Blind if args.no_evidence else {"V5": context_v5, "V6": context_v6}[args.arch].Session
    if args.no_evidence:
        pack = [dict(item, sources=[]) for item in pack]
    labels = {r["record_id"]: r for r in read_csv(args.claims or args.out / "split.csv")}
    master = {r["record_id"]: r for r in read_csv(args.master)}
    if args.live:
        kind = LiveV6Others if args.live == "others" else LiveV6
        pack = [dict(item, live=True, article=master[item["record_id"]]["factcheck_reference_url"]) for item in pack]
    saved = read_jsonl(path)
    done = {(r["setting"], r["record_id"]) for r in saved}
    spent = sum(r["usd"] for r in saved)
    settings = args.settings or SWEEP
    for setting in settings:
        model, effort = setting.split(":")
        os.environ.update(ASSESSMENT_URL=claude_provider.URL, ASSESSMENT_MODEL=model, CLAUDE_EFFORT=effort)
        get_settings.cache_clear()
        jobs = [item for item in pack if (setting, item["record_id"]) not in done]
        # Small groups keep any overshoot of the cap to a few claims.
        for i in range(0, len(jobs), args.workers):
            if spent >= args.max_usd:
                raise SystemExit(f"Stopped at the ${args.max_usd} cap. Raise --max-usd to resume.")
            # Ten searches is the most one claim can use.
            if args.reserve_credits is not None and search_credits() < args.reserve_credits + 10 * args.workers:
                print(f"Stopped to keep {args.reserve_credits} search credits. {len(jobs) - i} claims not run.", flush=True)
                break
            with ThreadPoolExecutor(args.workers) as pool, path.open("a", encoding="utf8") as f:
                for out in pool.map(lambda item: run_one(item, args.arch, kind), jobs[i:i+args.workers]):
                    out.update(setting=setting, usd=dollars(model, out["usage"]))
                    spent += out["usd"]
                    saved.append(out)
                    print(json.dumps(out, ensure_ascii=False), file=f, flush=True)
        print(f"{setting} done, ${spent:.2f} spent", flush=True)
    table = []
    for setting in settings:
        rows = [r for r in saved if r["setting"] == setting]
        pairs = [(expected({**master[r["record_id"]], **labels[r["record_id"]]}), r["result"].get("label")) for r in rows]
        m = measure([p for p in pairs if p[0]])
        table.append(dict(setting=setting, correct=m["correct"], eligible=m["eligible"], macro_f1=round(m["macro_f1"], 3),
                          wrong_decisive=m["decisive"]-m["decisive_correct"], main_score=round(m["decisive_accuracy"] or 0, 3),
                          coverage=round(m["coverage"] or 0, 3), failures=m["technical_failures"],
                          usd=round(sum(r["usd"] for r in rows), 4),
                          usd_per_100_claims=round(100*sum(r["usd"] for r in rows)/len(rows), 2),
                          seconds=round(sum(r["seconds"] for r in rows)/len(rows), 1)))
        print(table[-1])
    write_csv(args.out / "sweep.csv", table, list(table[0]))
    print("cheapest setting close to the best:", cheapest_good(table)["setting"])


# --- scoring -----------------------------------------------------------------
def wilson(k, n, z=1.96):
    if not n:
        return None
    p, d = k / n, 1 + z*z/n
    mid, half = p + z*z/(2*n), z * sqrt(p*(1-p)/n + z*z/(4*n*n))
    return [round((mid-half)/d, 4), round((mid+half)/d, 4)]


def measure(pairs, prevalence=None):
    """pairs holds (expected, predicted or None). None is a technical failure and counts as wrong."""
    n = len(pairs)
    hits = sum(e == p for e, p in pairs)
    done = [(e, p) for e, p in pairs if p]
    decisive = [(e, p) for e, p in done if p in LABELS[:2]]
    classes = {}
    for name in LABELS:
        tp = sum(e == p == name for e, p in pairs)
        actual, said = sum(e == name for e, _ in pairs), sum(p == name for _, p in pairs)
        classes[name] = dict(correct=tp, actual=actual, predicted=said, precision=ratio(tp, said),
                             recall=ratio(tp, actual), f1=ratio(2*tp, actual+said))
    present = [c for c in classes.values() if c["actual"]]
    weights = {k: (prevalence or {}).get(k, 0) for k, c in classes.items() if c["actual"]}
    top = Counter(e for e, _ in pairs).most_common(1)
    return dict(eligible=n, correct=hits, accuracy=ratio(hits, n), accuracy_95ci=wilson(hits, n),
                technical_failures=n-len(done), completed=len(done), completed_accuracy=ratio(hits, len(done)),
                decisive=len(decisive), decisive_coverage=ratio(len(decisive), n),
                decisive_correct=sum(e == p for e, p in decisive),
                decisive_accuracy=ratio(sum(e == p for e, p in decisive), len(decisive)),
                # Share of truly Supported or Contradicted claims that get either verdict.
                coverage=ratio(sum(e in LABELS[:2] for e, _ in decisive), sum(e in LABELS[:2] for e, _ in pairs)),
                macro_f1=ratio(sum(c["f1"] or 0 for c in present), len(present)), classes_present=len(present),
                prevalence_weighted_accuracy=ratio(sum(weights[k]*classes[k]["recall"] for k in weights),
                                                   sum(weights.values())),
                majority_baseline=dict(label=top[0][0], correct=top[0][1], accuracy=top[0][1]/n) if n else None,
                per_class=classes)


def expected(row):
    if row["source_label"] == AMBIGUOUS:
        return LABELS[3] if row.get("conflict_review", "").strip().lower() == "genuine" else None
    return MAP[row["source_label"]]


def explain(v4, v5):
    if v4["error"] or v5["error"]:
        return "technical: " + str(v4["error"] or v5["error"])
    dropped = Counter(a["rejection"] for e in v4["result"].get("evidence", []) for a in e.get("answers", []) if a["rejection"])
    parts = ["V4 exclusions: " + (", ".join(f"{k} x{n}" for k, n in dropped.items()) or "none")]
    if v5["result"].get("review_reasons"):
        parts.append("V5 second call: " + ", ".join(v5["result"]["review_reasons"]))
    return "; ".join(parts)


def score(args):
    rows = {r["record_id"]: r for r in read_csv(args.claims or args.out / "split.csv")}
    master = {r["record_id"]: r for r in read_csv(args.master)}
    evidence = {r["record_id"]: r for r in read_jsonl(args.evidence or args.out / "evidence.jsonl")}
    runs = defaultdict(dict)
    for r in read_jsonl(args.out / "runs.jsonl"):
        runs[r["record_id"]][r["arm"]] = r
    prevalence = Counter(MAP[r["source_label"]] for r in master.values()
                         if r["content_type"] == "Text" and r["source_label"] in MAP)
    audit_path = args.out / "citation_audit.csv"
    marks = {(a["record_id"], a["n"]): a["justified"] for a in read_csv(audit_path)} if audit_path.exists() else {}
    table, audit, pairs, clean = [], [], defaultdict(list), defaultdict(list)
    unscored, unfinished = 0, len(rows)
    for key, row in rows.items():
        if set(runs[key]) != {"V4", "V5"}:
            continue
        unfinished -= 1
        truth = expected({**master[key], **row})
        v4, v5 = runs[key]["V4"], runs[key]["V5"]
        r5 = v5["result"]
        got = {"V4": v4["result"].get("label"), "V5": r5.get("label"),
               "V5 first call": r5.get("first_label", r5.get("label")),
               "V5 unchecked model verdict": r5.get("model_verdict", r5.get("label"))}
        leaks = evidence[key]["leak_flags"]
        table.append(dict(record_id=key, source_label=master[key]["source_label"], expected=truth or "", **got,
                          changed=got["V4"] != got["V5"], why=explain(v4, v5) if got["V4"] != got["V5"] else "",
                          leak_flags=len(leaks), passages=len(evidence[key]["sources"]),
                          V4_calls=v4["usage"]["model_calls"], V5_calls=v5["usage"]["model_calls"],
                          V4_seconds=v4["seconds"], V5_seconds=v5["seconds"], error=v5["error"] or v4["error"] or ""))
        kept = [(e, a) for e in r5.get("evidence", []) for a in e["answers"] if not a["rejection"]]
        for n, (e, a) in enumerate(kept):
            assert e["passage"][a["start"]:a["end"]] == a["quote"], "Citation offsets do not match the passage"
            audit.append(dict(record_id=key, n=str(n), verdict=got["V5"], statement=a["statement"], direction=a["direction"],
                              basis=a["basis"], quote=a["quote"], context=a["context"], url=e["url"],
                              justified=marks.get((key, str(n)), "")))
        if not truth:
            unscored += 1
            continue
        for arm in ARMS:
            pairs[arm].append((truth, got[arm]))
            if not leaks:
                clean[arm].append((truth, got[arm]))
    done = [r for r in table if r["V4"] and r["V5"]]
    judged = [a for a in audit if a["justified"].strip()]
    summary = dict(
        claims=len(rows), unfinished=unfinished, conflict_labels_awaiting_review_or_excluded=unscored,
        arms={a: measure(p, prevalence) for a, p in pairs.items()},
        arms_without_leak_flagged_claims={a: measure(p, prevalence) for a, p in clean.items()},
        model_calls={a: sum(r[a + "_calls"] for r in table) for a in ("V4", "V5")},
        tokens={a: {k: sum(runs[r["record_id"]][a]["usage"].get(k, 0) for r in table) for k in ("input_tokens", "output_tokens")}
                for a in ("V4", "V5")},
        mean_seconds_including_rate_limit_pauses={a: ratio(sum(r[a + "_seconds"] or 0 for r in done),
                                                       sum(r[a + "_seconds"] is not None for r in done)) for a in ("V4", "V5")},
        citations=dict(accepted=len(audit), offsets_verified=len(audit), human_judged=len(judged),
                       justified=sum(a["justified"].strip().lower() in ("y", "yes", "1") for a in judged)))
    if table:
        write_csv(args.out / "results.csv", table, list(table[0]))
    if audit:
        write_csv(audit_path, audit, list(audit[0]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    for arm, m in summary["arms"].items():
        print(f"{arm:28} {m['correct']}/{m['eligible']} accuracy {m['accuracy']:.1%} CI {m['accuracy_95ci']} "
              f"macro F1 {m['macro_f1']:.3f} decisive {m['decisive_correct']}/{m['decisive']} failures {m['technical_failures']}")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("arms")}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=("split", "freeze", "gold", "replan", "run", "sweep", "score"))
    p.add_argument("--master", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--claims", type=Path, help="CSV with record_id, instead of OUT/split.csv")
    p.add_argument("--exclude", type=Path, action="append", default=[], help="CSV of claims already used")
    p.add_argument("--per-label", type=int, default=30)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--limit", type=int)
    p.add_argument("--evidence", type=Path, help="Saved evidence.jsonl to reuse, instead of OUT/evidence.jsonl")
    p.add_argument("--claude", metavar="MODEL", help="Use this Claude model instead of the configured one")
    p.add_argument("--arms", nargs="+", choices=("V4", "V5"), default=("V4", "V5"), help="Arms for run. score needs both")
    p.add_argument("--development", action="store_true", help="Make split choose from claims already used")
    p.add_argument("--retrieval", choices=("v4", "v5"), default="v4", help="Page reader for freeze")
    p.add_argument("--plans", type=Path, help="Earlier evidence.jsonl whose claim plans freeze reuses")
    p.add_argument("--arch", choices=("V5", "V6"), default="V5", help="Verdict step for sweep")
    p.add_argument("--live", choices=("blocked", "others"),
                   help="Make sweep search the web with V6. blocked hides all fact-checks, others only the source article")
    p.add_argument("--reserve-credits", type=int, help="Make a live sweep stop before Serper credits fall below this")
    p.add_argument("--annotations", type=Path, help="Folder with averitec_train.json and averitec_dev.json for gold")
    p.add_argument("--no-evidence", action="store_true", help="Make sweep ask the model without any passages")
    p.add_argument("--settings", nargs="+", metavar="MODEL:EFFORT", help="Settings for sweep")
    p.add_argument("--max-usd", type=float, default=5, help="Spending cap for sweep")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    if args.claude:
        os.environ.update(ASSESSMENT_URL=claude_provider.URL, ASSESSMENT_MODEL=args.claude)
        get_settings.cache_clear()
    if args.claude or args.stage == "sweep":
        os.environ.setdefault("V3_MIN_INTERVAL", "1.3")  # Claude's lowest tier allows more than Cohere's trial
        get_settings.cache_clear()
    {"split": make_split, "freeze": freeze, "gold": gold, "replan": replan, "run": run, "sweep": sweep, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
