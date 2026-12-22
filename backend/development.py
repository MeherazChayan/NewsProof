"""Small paired development study. No paid inference or final-test inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
from collections import Counter

from audit_v2 import baseline, OUT, ROOT
from evaluate import MAP, normalized, metrics
from free_sample import DATA
from app.config import get_settings
from app.services import contextual as v2
from app.services.context_v3 import Session
from app.services.retrieval_v3 import now
from app.services.search_providers import ProviderSearchResult, SerperSearchProvider, select_provider

TOOLS=ROOT/".venv/v3-tools"
MODEL="newsproof-qwen3-4b:q4_k_m"
SELECTION=(9,19,39,59)
LIMITS={"search":100,"model":160}
LEDGER=OUT/"attempts.jsonl"


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
    os.replace(tmp,path)


def cases():
    with DATA.open(encoding="utf-8-sig",newline="") as f:
        master={r["record_id"]:r for r in csv.DictReader(f)}
    frozen=baseline()
    assert len({frozen[i]["source_label"] for i in SELECTION})==4
    for i in SELECTION:
        row=frozen[i]
        original=master[row["record_id"]]
        assert row["language"]=="bn" and original["source_label"]==row["source_label"]
        for lang,text in (("en",original["input_text"]),("bn-translated",row["input_text"])):
            yield dict(index=i,record_id=row["record_id"],source_record_id=row["source_record_id"],
                       input_text=text,language=lang,source_label=row["source_label"],
                       expected=MAP.get(row["source_label"]),content_type="Text")


def references():
    # Link by original English input. Strict allowlist: no label, justification, fact-check article or model prediction.
    data={}
    for name in ("dev","train"):
        path=TOOLS/(name+".json")
        records=json.loads(path.read_text(encoding="utf8"))
        for case in cases():
            if case["language"]!="en" or ("development" in case["record_id"])!=(name=="dev"):
                continue
            found=[r for r in records if normalized(r["claim"])==normalized(case["input_text"])]
            if len(found)!=1:
                raise ValueError("Ambiguous evidence link")
            sources=[]
            for q in found[0]["questions"]:
                for a in q["answers"]:
                    answer=a["answer"].strip()
                    url=a.get("source_url")
                    if not url or not answer or answer.lower().startswith("debunked by") or answer in MAP:
                        continue
                    text=q["question"]+"\n"+answer
                    if a.get("boolean_explanation"):
                        text+="\n"+a["boolean_explanation"]
                    sources.append(dict(kind="reference",url=url,passage=text,published=None,
                        retrieved_at=None,collection=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            data[case["index"]]=sources
    return data


class StopBudget(Exception):
    pass


class StudySession(Session):
    def call(self,kind,stage,fn):
        def guarded():
            events=read_events()
            if sum(e["service"]==kind for e in events)>=LIMITS[kind]:
                raise StopBudget(kind+" budget")
            with LEDGER.open("a",encoding="utf8") as f:
                print(json.dumps(dict(service=kind,stage=stage,at=now())),file=f)
            return fn()
        return super().call(kind,stage,guarded)

    def legacy_model(self,task,data,usage):
        key=[MODEL,task,data]
        return self.cached("model",key,lambda:self.call("model","V2",lambda:v2.completion(task,data,usage)))

    def legacy_search(self,text):
        data=self.search(text)
        return ProviderSearchResult("serper",data["results"],None if data["results"] else "no_results")


def read_events():
    return [json.loads(x) for x in LEDGER.read_text().splitlines()] if LEDGER.exists() else []


def one(case,architecture,mode,arm,reference=None):
    start=time.monotonic()
    text=case["input_text"]
    direct=mode=="direct"
    session=StudySession([])
    variants=["V2"] if architecture=="V2" else ["V3-A","V3-B"]
    results={name:dict(**case,architecture=name,mode=mode,arm=arm,model=MODEL,claims=[],
                       predicted=None,status="Unable to Assess",error=None) for name in variants}
    try:
        if architecture=="V2":
            plans=([v2.Claim(text=text,components=[text])] if direct else
                   v2.extract(text,"",session.usage,complete=session.legacy_model))
        else:
            plans=session.plans(text,"",direct)
        seen=set()
        for plan in plans:
            original=plan.model_dump() if architecture=="V2" else plan
            if original["text"] in seen:
                continue
            seen.add(original["text"])
            try:
                if architecture=="V2":
                    assessment={"V2":v2.verify(plan,"",session.usage,complete=session.legacy_model,search=session.legacy_search)}
                else:
                    assessment=session.compare(plan,reference=reference)
                for name in variants:
                    results[name]["claims"].append({**original,**assessment[name]})
            except StopBudget:
                raise
            except Exception as exc:
                session.note("claim",exc)
                for row in results.values():
                    row["claims"].append({**original,"label":None,"error":session.notes[-1]})
        for row in results.values():
            claims=row["claims"]
            exact=[c for c in claims if normalized(c["text"])==normalized(text)]
            row["preserved"]=any(c["text"]==text for c in claims)
            row["aligned"]=len(exact)==1
            row["processed"]=all(c.get("label") for c in claims)
            if not claims:
                row["status"]="No Checkable Claim"
            elif len(exact)==1 and exact[0].get("label"):
                row.update(status="classified",predicted=exact[0]["label"],S_plus=exact[0]["S_plus"],S_minus=exact[0]["S_minus"])
            elif not exact and row["processed"]:
                row["status"]="alignment_required"
            else:
                row["error"]="Claim assessment failed"
    except StopBudget:
        raise
    except Exception as exc:
        session.note("processing",exc)
        for row in results.values():
            row["error"]=session.notes[-1]
    for row in results.values():
        row.update(usage=session.usage,notes=session.notes,seconds=time.monotonic()-start)
    return list(results.values())


def summary(rows):
    n=len(rows)
    result=dict(attempted=n,statuses=Counter(r["status"] for r in rows),
                mean_seconds=sum(r["seconds"] for r in rows)/n,
                retrieval_errors=sum(any("search:" in s or "serper:" in s or "retrieval" in s for s in r["notes"]) for r in rows),
                page_errors=sum(sum(s.startswith("page:") for s in r["notes"]) for r in rows),
                calls=Counter(u["service"] for r in rows for u in r["usage"] if "service" in u))
    for key in ("processed","preserved","aligned"):
        total=sum(bool(r.get(key)) for r in rows)
        result[key]=dict(numerator=total,denominator=n,rate=total/n)
    for three in (False,True):
        m=metrics(rows,three)
        correct=m["classified"]-len(m["incorrect"])
        # Predeclared majority of the frozen V2 data: Refuted (Contradicted).
        majority=sum(r["expected"]=="Contradicted" for r in rows)
        m.update(correct=correct,correct_per_attempt=correct/n,attempted=n,
                 majority_label="Contradicted",majority_correct=majority,
                 majority_accuracy=majority/m["eligible"] if m["eligible"] else None,
                 majority_on_scored=sum(r["expected"]=="Contradicted" and bool(r["predicted"]) for r in rows),
                 macro_f1_classes=sum(x["f1"] is not None for x in m["per_class"].values()))
        for k,values in m["per_class"].items():
            values.update(tp=m["confusion"][k][k],predicted=sum(v[k] for v in m["confusion"].values()),
                          actual=sum(m["confusion"][k].values()))
        result["three" if three else "four"]=m
    return result


def export():
    paths=sorted((OUT/"runs").glob("*.json"))
    rows=[r for p in paths for r in json.loads(p.read_text(encoding="utf8"))]
    report={}
    for lang in ("en","bn-translated"):
        for arm,mode in (("live","workflow"),("live","direct"),("reference","direct")):
            for method in ("V2","V3-A","V3-B"):
                group=[r for r in rows if (r["language"],r["arm"],r["mode"],r["architecture"])==(lang,arm,mode,method)]
                if group:
                    report["/".join((lang,arm,mode,method))]=summary(group)
    write(OUT/"metrics.json",dict(groups=report,attempts=Counter(e["service"] for e in read_events()),
         planned_rows=64,finished_rows=len(rows),paired_sources=4))
    with (OUT/"results.csv").open("w",newline="",encoding="utf-8-sig") as f:
        keys="record_id source_record_id language source_label expected architecture model arm mode predicted status S_plus S_minus processed preserved aligned seconds error notes".split()
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(len(rows),"results",Counter(e["service"] for e in read_events()),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--arm",choices=["live","reference","both"],default="both")
    parser.add_argument("--baseline-only",action="store_true")
    args=parser.parse_args()
    if not args.run:
        return export()
    cfg=get_settings()
    cfg.assessment_url="http://127.0.0.1:18766/api/chat"
    cfg.assessment_key=""
    cfg.assessment_model=MODEL
    cfg.v3_cache=str(OUT/"cache")
    cfg.v3_cache_hours=720
    cfg.v3_min_interval=0
    cfg.v3_pages=6
    cfg.v3_passages=4
    cfg.v3_queries=5
    cfg.v3_model_calls=8
    cfg.v3_retries=1
    refs=references() if args.arm!="live" else {}
    if args.arm!="reference":
        assert isinstance(select_provider(cfg),SerperSearchProvider)
    import httpx
    assert MODEL in [m["name"] for m in httpx.get("http://127.0.0.1:18766/api/tags").json()["models"]]
    for arm,mode in (("live","direct"),("live","workflow"),("reference","direct")):
        if args.arm not in ("both",arm):
            continue
        for case in cases():
            for architecture in (["V3"] if arm=="reference" else ["V2","V3"]):
                if args.baseline_only and architecture!="V2":
                    continue
                path=OUT/"runs"/f"{arm}-{mode}-{case['index']}-{case['language']}-{architecture}.json"
                if path.exists():
                    continue
                try:
                    rows=one(case,architecture,mode,arm,refs[case["index"]] if arm=="reference" else None)
                except StopBudget as exc:
                    print(exc)
                    return export()
                write(path,rows)
                print(path.name,rows[0]["status"],rows[0]["error"],flush=True)
                if any("provider_limit_reached" in note or "provider_auth_failed" in note for note in rows[0]["notes"]):
                    return export()
    export()


if __name__=="__main__":
    main()
