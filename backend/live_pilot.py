"""Bounded pilot using the real FastAPI handlers and configured external services."""
import csv
import hashlib
import json
import logging
import os
import random
import time
from collections import Counter
from pathlib import Path

from evaluate import evaluate, summarize

out = Path("pilot-live50")
dataset = Path("../../newsproof_master.csv")


def sample():
    with dataset.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rng = random.Random(42)
    rng.shuffle(rows)
    seen = set()
    selected = []
    for mode, target in [("Text",25),("URL",18),("Image and text",7)]:
        for row in rows:
            if row["content_type"] == mode and row["source_record_id"] not in seen:
                selected.append(row)
                seen.add(row["source_record_id"])
                target -= 1
                if not target:
                    break
    assert len(seen) == 50
    return selected


def main():
    out.mkdir(exist_ok=True)
    os.environ.update(DATABASE_URL=f"sqlite:///{out}/pilot.db", UPLOAD_DIR=str(out/"uploads"),
                      REDIS_URL="redis://127.0.0.1:6379/0")
    from fastapi.testclient import TestClient
    from app.main import app
    from app.database import Base, engine
    from app.services import contextual
    from app.services.search_providers import SerperSearchProvider
    logging.disable(logging.CRITICAL)
    Base.metadata.create_all(engine)
    path = out/"raw.jsonl"
    rows = list(map(json.loads,path.read_text(encoding="utf8").splitlines())) if path.exists() else []
    picks = sample()
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert all(r["record_id"] == picks[i]["record_id"] and r["dataset_sha256"] == digest for i,r in enumerate(rows))
    original = contextual.completion
    search = SerperSearchProvider.search
    last = 0
    counts = Counter()
    for r in rows:
        counts.update(r["calls"])

    def paced(task,data,usage):
        nonlocal last
        if counts["cohere"] >= 180:
            raise contextual.Unavailable("Pilot model cap")
        time.sleep(max(0,last+3.2-time.monotonic()))
        last = time.monotonic()
        counts["cohere"] += 1
        try:
            return original(task,data,usage)
        except contextual.httpx.HTTPStatusError as exc:
            raise contextual.Unavailable(f"Model HTTP {exc.response.status_code}") from exc

    def bounded(self,*args,**kwargs):
        if counts["serper"] >= 130 or counts["cohere"] >= 180:
            raise contextual.Unavailable("Pilot request cap")
        counts["serper"] += 1
        return search(self,*args,**kwargs)

    contextual.completion = paced
    SerperSearchProvider.search = bounded
    with TestClient(app,raise_server_exceptions=False) as client, path.open("a",encoding="utf8") as raw:
        for row in picks[len(rows):]:
            before = counts.copy()
            result = evaluate(client,row,dataset.parent,{})
            result.update(calls=dict(counts-before),dataset_sha256=digest,config="dis-1-serper-cohere-v2-seed42")
            rows.append(result)
            print(json.dumps(result,ensure_ascii=False),file=raw,flush=True)
            print(len(rows),result["content_type"],result["status"],dict(counts),flush=True)
    stats=summarize(rows)
    stats["attempted_calls"]=dict(counts)
    (out/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    with (out/"records.csv").open("w",encoding="utf-8-sig",newline="") as f:
        keys="record_id source_record_id content_type source_label expected predicted S_plus S_minus status seconds error".split()
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
