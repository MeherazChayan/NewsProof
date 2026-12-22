"""Run from backend/. The reference claim is used only after the API returns."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import time
import unicodedata

import httpx

LABELS = ["Supported", "Contradicted", "Insufficient Evidence", "Conflicting Evidence"]
AMBIGUOUS = "Conflicting Evidence/Cherrypicking"
MAP = {"Supported": LABELS[0], "Refuted": LABELS[1], "Not Enough Evidence": LABELS[2]}
MODES = ["Text", "URL", "Image and text"]


def submit(client, row, root):
    mode = row["content_type"]
    if mode == "Text":
        return client.post("/api/v1/verify/text", json={"text": row["input_text"]})
    if mode == "URL":
        return client.post("/api/v1/verify/url", json={"url": row["input_url"]})
    if mode != "Image and text":
        raise ValueError("Unsupported modality")
    with ExitStack() as stack:
        files = []
        for name in json.loads(row["image_files"]):
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("Invalid asset path")
            stream = stack.enter_context(path.open("rb"))
            files.append(("additional" if files else "file", (path.name, stream, mimetypes.guess_type(name)[0])))
        if not files:
            raise FileNotFoundError("No image references")
        return client.post("/api/v1/verify/image", files=files, data={"caption_or_claim":row["input_text"]})


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).casefold()).strip(" .।")


def evaluate(client, row, root, reviews):
    start = time.perf_counter()
    review = reviews.get(row["record_id"], {})
    expected = MAP.get(row["source_label"])
    if row["source_label"] == AMBIGUOUS and review.get("label") in LABELS:
        expected = review["label"]
    result = {k:row[k] for k in ("record_id","source_record_id","content_type","source_label")}
    result.update(expected=expected,expected_three="Uncertain" if expected in LABELS[2:] or (not expected and row["source_label"] == AMBIGUOUS) else expected, predicted=None, S_plus=None, S_minus=None, evidence=[],
                  status="failed", error=None, model=None, version=None, usage=[], claims=[])
    try:
        response = submit(client, row, root)
        response.raise_for_status()
        data = response.json()
        report = data["analysis_report"]
        result.update(job_id=data["job_id"], **{k:report[k] for k in ("claims","model","version","usage","metadata","limitations")})
        result["processing_status"] = report["status"]
        claims = report["claims"]
        if not claims:
            inaccessible = row["content_type"] == "URL" and any(
                x.startswith(("URL extraction failed", "Article unavailable")) for x in report["limitations"])
            result.update(status="inaccessible" if inaccessible else report["status"],error=report["limitations"])
        else:
            target = review.get("claim") or row["reference_claim"]
            matches = [claim for claim in claims if normalized(claim["text"]) == normalized(target)]
            if len(matches) != 1:
                result.update(status=report["status"] if report["status"] == "Unable to Assess" else "alignment_required",
                              error={"alignment":"No unique reference match","processing":[c.get("error") for c in claims]})
            else:
                claim = matches[0]
                result.update(predicted=claim["label"], status="classified" if claim["label"] else claim["status"],
                              error=claim.get("error"), **{k:claim[k] for k in ("S_plus","S_minus","evidence")})
    except FileNotFoundError as exc:
        result.update(status="inaccessible",error=str(exc))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__} {exc}"
    result["seconds"] = time.perf_counter() - start
    return result


def ratio(a,b):
    return a/b if b else None


def metrics(rows, three):
    labels = LABELS[:2] + ["Uncertain"] if three else LABELS
    matrix = {x:dict.fromkeys(labels,0) for x in labels}
    def collapse(x):
        return "Uncertain" if three and x in LABELS[2:]+[AMBIGUOUS] else x
    incorrect = []
    eligible = 0
    for row in rows:
        truth = collapse(row["expected"] or row["source_label"])
        pred = collapse(row["predicted"])
        if truth not in labels:
            continue
        eligible += 1
        if pred in labels:
            matrix[truth][pred] += 1
            if truth != pred:
                incorrect.append(row["record_id"])
    count = sum(sum(line.values()) for line in matrix.values())
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        actual = sum(matrix[label].values())
        predicted = sum(line[label] for line in matrix.values())
        per_class[label] = dict(precision=ratio(tp,predicted), recall=ratio(tp,actual), f1=ratio(2*tp,actual+predicted))
    scores = [v["f1"] for v in per_class.values() if v["f1"] is not None]
    return dict(eligible=eligible, classified=count, coverage=ratio(count,eligible),
                accuracy=ratio(count-len(incorrect),count), macro_f1=ratio(sum(scores),len(scores)),
                confusion=matrix, per_class=per_class, incorrect=incorrect)


def summary(rows):
    statuses = Counter(r["status"] for r in rows)
    return dict(records=len(rows), statuses=statuses, inaccessible=statuses["inaccessible"],
                failed=len(rows)-statuses["classified"]-statuses["inaccessible"],
                completion_rate=ratio(statuses["classified"],len(rows)),
                mean_seconds=ratio(sum(r["seconds"] for r in rows),len(rows)),
                four=metrics(rows,False), three=metrics(rows,True))


def summarize(rows):
    # Predeclared priority independent of success or label. Never substitute a successful sibling.
    def unique(group):
        selected = {}
        for r in sorted(group,key=lambda r:(MODES.index(r["content_type"]),r["record_id"])):
            selected.setdefault(r["source_record_id"],r)
        return list(selected.values())
    usage = [u for row in rows for u in row.get("usage",[]) if u]
    calls = Counter(u["provider"] for u in usage if u.get("configured"))
    tokens = Counter()
    for u in usage:
        for key, value in (u.get("tokens") or {}).items():
            if type(value) == int:
                tokens[key] += value
    return {"overall":summary(unique(rows)),
            "service_usage":{"configured_search_attempts":calls, "model_responses":sum("model" in u for u in usage),
                             "reported_tokens": tokens, "cost":None},
            "modalities":{m:summary(unique([r for r in rows if r["content_type"]==m])) for m in MODES},
            "workflow":dict(statuses=Counter(r["status"] for r in rows),
                completion_rate=ratio(sum(r["status"]=="classified" for r in rows),len(rows)),
                mean_seconds=ratio(sum(r["seconds"] for r in rows),len(rows)))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--assets",type=Path)
    parser.add_argument("--reviews",type=Path)
    parser.add_argument("--out",type=Path,default=Path("pilot"))
    parser.add_argument("--api",default="http://localhost:8000")
    parser.add_argument("--pilot",type=int,default=1,help="First N per modality")
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--config",required=True,help="Deployment/configuration revision without secrets")
    args = parser.parse_args()
    reviews = json.loads(args.reviews.read_text(encoding="utf8")) if args.reviews else {}
    with args.csv.open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    if not args.full:
        rows = [r for mode in MODES for r in [x for x in rows if x["content_type"]==mode][:args.pilot]]
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    digest = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    with httpx.Client(base_url=args.api,timeout=300) as client, (args.out/"raw.jsonl").open("x",encoding="utf8") as raw:
        for row in rows:
            result = evaluate(client,row,args.assets or args.csv.parent,reviews)
            result.update(config=args.config,dataset_sha256=digest,review=reviews.get(row["record_id"]))
            results.append(result)
            print(json.dumps(result,ensure_ascii=False),file=raw,flush=True)
    stats = summarize(results)
    (args.out/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    with (args.out/"errors.jsonl").open("w",encoding="utf8") as errors:
        for r in results:
            if r["status"] != "classified" or r["expected"] != r["predicted"]:
                kind = r["status"] if not r["predicted"] else "mapping_review" if not r["expected"] else "incorrect"
                print(json.dumps(dict(category=kind,**r),ensure_ascii=False),file=errors)
    print(json.dumps(stats["workflow"]))


if __name__ == "__main__":
    main()
