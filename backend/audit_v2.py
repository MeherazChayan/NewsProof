"""Forensic checks on frozen outputs only. No service calls."""
import csv
import json
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from zipfile import ZipFile
from evaluate import normalized
from app.services.decision import label

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "development"
OUT.mkdir(parents=True, exist_ok=True)


def baseline():
    with ZipFile(ROOT/"baselines/v2/v2.zip") as archive:
        def read(name):
            return archive.read("backend/benchmark-free/"+name).decode("utf-8-sig")
        rows = list(map(json.loads, read("raw.jsonl").splitlines()))
        summary = json.loads(read("summary.json"))
        records = list(csv.DictReader(read("records.csv").splitlines()))
        errors = list(csv.DictReader(read("errors.csv").splitlines()))
    assert len(records)==len(rows)==summary["overall"]["records"]
    assert {e["record_id"] for e in errors}=={r["record_id"] for r in rows if not r["predicted"] or r["expected"]!=r["predicted"]}
    for row, record in zip(rows,records,strict=True):
        assert record["record_id"]==row["record_id"] and record["predicted"]==(row["predicted"] or "")
    return rows


def audit():
    rows=baseline()
    details=[]
    for row in rows:
        claims=row["claims"]
        evidence=[e for c in claims for e in c.get("evidence",[])]
        sim=max((SequenceMatcher(None,normalized(row["input_text"]),normalized(c["text"])).ratio() for c in claims),default=0)
        details.append(dict(index=row["index"],record_id=row["record_id"],language=row["language"],
            status=row["status"],claims=len(claims),best_string_similarity=round(sim,3),
            missed_refutation=row["expected"]=="Contradicted" and row["predicted"]=="Insufficient Evidence",
            plus=row["S_plus"],minus=row["S_minus"],passages=len(evidence),
            zero_relevance=sum(e["R"]==0 for e in evidence),zero_context=sum(e["T"]==0 for e in evidence),
            no_direction=sum(e["direction"]==0 for e in evidence),
            negative=sum(e["direction"]==-1 for e in evidence),positive=sum(e["direction"]==1 for e in evidence),
            repeated_origin=len(evidence)-len({e["origin"] for e in evidence}),
            search_failures=sum(bool(u.get("failure")) and u["failure"]!="no_results" for u in row["usage"]),
            errors=" ".join(str(c["error"]) for c in claims if c.get("error")),
            decision_mismatch=sum(c["label"]!=label(c["S_plus"],c["S_minus"]) for c in claims if c["label"])))
    with (OUT/"audit.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)
    groups={}
    for name,group in [("all",details),("misaligned",[x for x in details if x["status"]=="alignment_required"]),
                       ("missed",[x for x in details if x["missed_refutation"]]),
                       ("bn",[x for x in details if x["language"]=="bn"])]:
        groups[name]=dict(rows=len(group),claim_counts=Counter(x["claims"] for x in group),
            errors=Counter(e for x in group for e in x["errors"].split()),
            insufficient_no_negative=sum(x["negative"]==0 for x in group),
            totals={k:sum(x[k] for x in group) for k in ("passages","positive","negative","zero_relevance","zero_context","no_direction","search_failures","decision_mismatch")})
    (OUT/"audit.json").write_text(json.dumps(groups,indent=2))


if __name__=="__main__":
    audit()
