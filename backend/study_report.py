"""Recompute denominators and validate evidence identity across options before export."""
from collections import Counter
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from development import OUT, ROOT, export, read_events, write
from app.services.decision import label


def build():
    export()
    data=json.loads((OUT/"metrics.json").read_text())
    if data["finished_rows"]!=64:
        raise RuntimeError("Study incomplete")
    rows=[]
    for path in sorted((OUT/"runs").glob("*.json")):
        group=json.loads(path.read_text(encoding="utf8"))
        rows.extend(group)
        if len(group)==2:
            a,b=group
            assert a["usage"]==b["usage"]
            for ca,cb in zip(a["claims"],b["claims"],strict=True):
                assert ca["text"]==cb["text"]
                for ea,eb in zip(ca.get("evidence",[]),cb.get("evidence",[]),strict=True):
                    assert {k:v for k,v in ea.items() if k!="Q"}=={k:v for k,v in eb.items() if k!="G"}
                    assert ea["Q"]==min(ea[k] for k in "RATD")
                    assert eb["G"]==int(ea["Q"]>0)
    assert len({(r["index"],r["language"],r["mode"],r["arm"],r["architecture"]) for r in rows})==64
    for r in rows:
        if r["predicted"]:
            assert r["predicted"]==label(r["S_plus"],r["S_minus"])
        if r["arm"]=="reference":
            assert not any(x.get("service")=="search" for x in r["usage"])
            assert all(s["kind"]=="reference" for c in r["claims"] for s in c.get("evidence",[]))
    write(OUT/"details.json",rows)
    with (OUT/"comparison.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["language","arm","mode","architecture","mapping","attempted","eligible","scored","correct",
                    "accuracy","macro_f1","f1_class_count","coverage","correct_per_attempt","processed","completion_rate",
                    "preserved","aligned","majority_correct","majority_accuracy","majority_on_scored","mean_seconds","page_errors","retrieval_errors"])
        for key,g in data["groups"].items():
            for mode in ("four","three"):
                m=g[mode]
                w.writerow([*key.split("/"),mode,m["attempted"],m["eligible"],m["classified"],m["correct"],
                            m["accuracy"],m["macro_f1"],m["macro_f1_classes"],m["coverage"],m["correct_per_attempt"],
                            g["processed"]["numerator"],g["processed"]["rate"],g["preserved"]["numerator"],g["aligned"]["numerator"],
                            m["majority_correct"],m["majority_accuracy"],m["majority_on_scored"],g["mean_seconds"],g["page_errors"],g["retrieval_errors"]])
    with (OUT/"errors.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["record_id","language","arm","mode","architecture","stage","expected","prediction","diagnostics"])
        for r in rows:
            if not r["predicted"] or r["predicted"]!=r["expected"] or r["notes"]:
                stage=r["status"] if not r["predicted"] else "mapping review" if not r["expected"] else "incorrect" if r["predicted"]!=r["expected"] else "limitations"
                w.writerow([r[k] for k in ("record_id","language","arm","mode","architecture")]+[stage,r["expected"],r["predicted"],json.dumps(r["notes"],ensure_ascii=False)])
    print(Counter(e["stage"] for e in read_events()))
    for k,g in data["groups"].items():
        m=g["four"]
        print(k,m["correct"],m["classified"],m["macro_f1"],g["three"]["correct"],g["three"]["classified"],g["page_errors"],g["preserved"]["numerator"],g["aligned"]["numerator"])
    with ZipFile(OUT/"development.zip","w",ZIP_DEFLATED) as z:
        for file in ("metrics.json","comparison.csv","results.csv","errors.csv","details.json","attempts.jsonl","audit.csv","audit.json","RESULTS.md","before-grounding/metrics.json","before-grounding/results.csv"):
            if (OUT/file).exists():
                z.write(OUT/file,file)
        z.write(ROOT/"docs/contextual-v3.md","contextual-v3.md")


if __name__=="__main__":
    build()
