"""Turn the saved V4 development run into the frozen-evidence format of verdict_eval.py. No provider calls.

python import25.py benchmark25/import benchmark25/paired
"""
import hashlib
import json
import sys
from pathlib import Path

from app.services import context_v4
from verdict_eval import LEAK, settings_for, write_csv

KEEP = ("url", "title", "published", "author", "publisher", "retrieved_at", "kind", "passage", "query", "discovered_url")


class Replay(context_v4.Session):
    """Rebuild the evidence of the failed record from the cache. A cache miss is an error."""
    sources = ()

    def cached(self, kind, key, operation):
        ident = hashlib.sha256(json.dumps([kind, key], sort_keys=True).encode()).hexdigest()
        return json.loads((self.root / kind / (ident + ".json")).read_text(encoding="utf8"))

    def assess(self, plan, sources):
        self.sources = sources
        raise LookupError


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    claims, evidence, runs = [], [], []
    for path in sorted((root / "experiments/v4-english25").glob("??.json")):
        r = json.loads(path.read_text(encoding="utf8"))
        saved = r.get("result")
        if saved:
            sources = saved["evidence"]
        else:
            config = settings_for().model_copy(update=dict(v3_followup=True, v3_cache=str(root / "backend/uploads/v3-cache"),
                                                           assessment_url="https://api.cohere.com/v2/chat",
                                                           assessment_model="command-a-03-2025", cohere_api_key="cached"))
            session = Replay([], config)
            try:
                session.compare(r["plan"])
            except LookupError:
                sources = session.sources
        # Ratings, directions and answers from V4 must not reach the other arm.
        sources = [{k: s[k] for k in KEEP if k in s} for s in sources]
        claims.append(dict(record_id=r["id"], conflict_review=""))
        evidence.append(dict(record_id=r["id"], plan=r["plan"], sources=sources, error=None, notes=r["notes"], usage={},
                             leak_flags=[i for i, s in enumerate(sources) if LEAK.search(s["passage"]+" "+(s.get("title") or ""))]))
        runs.append(dict(record_id=r["id"], arm="V4", error=None if saved else r["error"], result=saved or {}, notes=r["notes"],
                         usage=dict(model_calls=2, cached=0, rerank=0, searches=0), seconds=None))
    write_csv(out / "claims.csv", claims, ["record_id", "conflict_review"])
    for name, rows in (("evidence", evidence), ("runs", runs)):
        (out / (name + ".jsonl")).write_text("".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows), encoding="utf8")
    print(len(claims), "claims", [len(e["sources"]) for e in evidence])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
