"""Resume in groups of ten. Only submitted text and search evidence leave the machine."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
from threading import Lock, Event
import time

from free_sample import sample, OUT
from evaluate import normalized, summarize


def save(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")


def summarize_run():
    rows = [json.loads(p.read_text(encoding="utf8")) for p in sorted(OUT.glob("row-*.json"))]
    n = 0
    for index,row in enumerate(rows):
        if row["index"]!=index or row.get("interrupted"):
            break
        n=index+1
    n=n//10*10
    if not n:
        return
    complete = rows[:n]
    assert [r["index"] for r in complete] == list(range(n))
    assert sum(r["language"]=="bn" for r in complete)==n//10
    stats = summarize(complete)
    stats["languages"] = {lang:summarize([r for r in complete if r["language"]==lang])["overall"] for lang in ("en","bn")}
    stats["attempts"] = dict(Counter((OUT/"calls.log").read_text().splitlines()))
    stats["outside_complete_groups"] = len(rows)-n
    save(OUT/"summary.json",stats)
    with (OUT/"records.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames="index record_id source_record_id language source_label expected predicted status S_plus S_minus seconds error".split(),extrasaction="ignore")
        writer.writeheader()
        writer.writerows(complete)
    with (OUT/"raw.jsonl").open("w",encoding="utf8") as f:
        for row in complete:
            print(json.dumps(row,ensure_ascii=False),file=f)
    print(n,stats["overall"]["statuses"],stats["attempts"],flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.run:
        return summarize_run()
    from app.services import contextual as ctx
    from app.services.search_providers import SerperSearchProvider, select_provider
    from evaluate import MAP
    logging.disable(logging.CRITICAL)
    settings=ctx.get_settings()
    assert isinstance(select_provider(settings),SerperSearchProvider)
    assert settings.assessment_url=="https://api.cohere.com/v2/chat" and settings.assessment_key
    pool=sample()
    logfile=OUT/"calls.log"
    logfile.touch(exist_ok=True)
    counts=Counter(logfile.read_text().splitlines())
    lock,stop=Lock(),Event()
    last=0
    original=ctx.completion
    search=SerperSearchProvider.search

    def gate(service):
        nonlocal last
        with lock:
            if stop.is_set() or counts["cohere"]>=985 or counts["serper"]>=985:
                stop.set()
                raise ctx.Unavailable("Run stopped at request limit")
            if service=="cohere":
                time.sleep(max(0,last+3.15-time.monotonic()))
                last=time.monotonic()
            counts[service]+=1
            with logfile.open("a") as f:
                print(service,file=f)

    def paced(*args,**kw):
        gate("cohere")
        try:
            return original(*args,**kw)
        except ctx.httpx.HTTPStatusError as exc:
            code=exc.response.status_code
            if code in (401,402,403,429):
                stop.set()
            raise ctx.Unavailable(f"Cohere HTTP {code}") from exc

    def limited(*args,**kw):
        gate("serper")
        result=search(*args,**kw)
        if result.failure_reason in ("provider_limit_reached","provider_auth_failed"):
            stop.set()
        return result

    ctx.completion=paced
    SerperSearchProvider.search=limited

    def explain(exc):
        return str(exc) if isinstance(exc,ctx.Unavailable) else type(exc).__name__

    def process(i):
        path=OUT/f"row-{i:04}.json"
        if stop.is_set() or (path.exists() and not json.loads(path.read_text(encoding="utf8")).get("interrupted")):
            return
        row=pool[i]
        r={k:row[k] for k in ("record_id","source_record_id","content_type","language","source_label","input_text")}
        r.update(index=i,expected=MAP.get(row["source_label"]),predicted=None,S_plus=None,S_minus=None,
                 claims=[],usage=[],error=None,status="Unable to Assess",model=settings.assessment_model,version="dis-1")
        t=time.monotonic()
        try:
            extracted=ctx.extract(" ".join(row["input_text"].split()),"",r["usage"])
            seen=set()
            for c in extracted:
                if c.text.strip() in seen:
                    continue
                seen.add(c.text.strip())
                try:
                    outcome=ctx.verify(c,"",r["usage"])
                except Exception as exc:
                    outcome=dict(label=None,error=explain(exc))
                r["claims"].append({**c.model_dump(),**outcome})
            matches=[c for c in r["claims"] if normalized(c["text"])==normalized(row["reference_claim"])]
            if not extracted:
                r["status"]="No Checkable Claim"
            elif len(matches)==1 and matches[0]["label"]:
                m=matches[0]
                r.update(status="classified",predicted=m["label"],S_plus=m["S_plus"],S_minus=m["S_minus"])
            elif not matches and any(c["label"] for c in r["claims"]):
                r.update(status="alignment_required",error="No exact match")
            else:
                r["error"]=[c.get("error") for c in r["claims"]]
        except Exception as exc:
            r["error"]=explain(exc)
        r["seconds"]=round(time.monotonic()-t,3)
        r["interrupted"]=stop.is_set() and (r["status"]=="Unable to Assess" or any(c.get("error") for c in r["claims"]))
        save(path,r)

    with ThreadPoolExecutor(max_workers=7) as executor:
        for i in range(0,len(pool),10):
            if stop.is_set() or counts["cohere"]>965:
                break
            list(executor.map(process,range(i,i+10)))
            summarize_run()
            if stop.is_set():
                break
    summarize_run()


if __name__=="__main__":
    main()
