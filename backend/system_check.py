"""Isolated, restartable system run for the local NewsProof master CSV."""
import asyncio
import csv
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluate import MODES, evaluate, normalized, summarize

dataset = Path("../../newsproof_master.csv").resolve()
out = Path("benchmark-system")


def worker(args):
    number, rows = args
    os.environ.update(DATABASE_URL=f"sqlite:///{out}/test-{number}.db",
                      REDIS_URL="redis://127.0.0.1:6379/0", UPLOAD_DIR=str(out/"uploads"))
    from fastapi.testclient import TestClient
    from app.main import app
    from app.database import Base, engine
    from app.services import report
    logging.disable(logging.CRITICAL)
    Base.metadata.create_all(engine)
    original = report.fetch_url_content

    async def bounded(url, fast_mode=False):
        return await asyncio.wait_for(original(url, fast_mode=True), timeout=30)

    report.fetch_url_content = bounded
    with TestClient(app, raise_server_exceptions=False) as client, (out/f"part-{number}.jsonl").open("a",encoding="utf8") as f:
        for row in rows:
            r = evaluate(client,row,dataset.parent,{})
            r["matched"] = sum(normalized(c["text"]) == normalized(row["reference_claim"]) for c in r["claims"]) == 1
            r["missing_images"] = sum(not (dataset.parent/name).is_file() for name in json.loads(row["image_files"]))
            print(json.dumps(r,ensure_ascii=False),file=f,flush=True)


def read():
    return {r["record_id"]:r for p in out.glob("part-*.jsonl") for r in map(json.loads,p.read_text(encoding="utf8").splitlines())}


def main():
    out.mkdir(exist_ok=True)
    with dataset.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(set(r["record_id"] for r in rows)) == len(rows)
    done=read()
    if sys.argv[1] != "summary":
        mode=sys.argv[1]
        batch=[r for r in rows if (r["content_type"]=="URL") == (mode=="url") and r["record_id"] not in done]
        n=8 if mode=="url" else 1
        if mode=="url":
            import random
            random.Random(42).shuffle(batch)
        with ProcessPoolExecutor(n) as pool:
            list(pool.map(worker,[(mode+str(i),batch[i::n]) for i in range(n)]))
        done=read()
    print(len(done),Counter(r["status"] for r in done.values()))
    if len(done)!=len(rows):
        return
    results=[done[r["record_id"]] for r in rows]
    stats=summarize(results)
    stats["dataset_sha256"]=hashlib.sha256(dataset.read_bytes()).hexdigest()
    with (out/"records.csv").open("w",encoding="utf-8-sig",newline="") as f:
        keys="record_id source_record_id content_type source_label expected predicted S_plus S_minus status matched missing_images seconds".split()
        w=csv.writer(f)
        w.writerow(keys+["claims","http_status","reason"])
        for r in results:
            reasons=sorted(set(c.get("error") for c in r["claims"] if c.get("error")))
            w.writerow([r[k] for k in keys]+[len(r["claims"]),r.get("metadata",{}).get("http_status"),str(reasons or r["error"])])
    (out/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    with (out/"raw.jsonl").open("w",encoding="utf8") as f:
        for r in results:
            print(json.dumps(r,ensure_ascii=False),file=f)
    for m in MODES:
        group=[r for r in results if r["content_type"]==m]
        print(m,Counter(r["status"] for r in group),sum(r["matched"] for r in group))


if __name__=="__main__":
    main()
