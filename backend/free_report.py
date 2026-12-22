"""Validate the recorded benchmark and export an offline report. No API calls."""
import csv
import json
import re
from collections import Counter
from html import escape
from zipfile import ZipFile, ZIP_DEFLATED

from app.services.decision import Evidence, assess
from evaluate import summarize, normalized, MAP
from free_sample import OUT, sample


def table(headers, data):
    def cells(tag, values):
        return "<tr>"+"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in values)+"</tr>"
    return "<table>"+cells("th",headers)+"".join(cells("td",r) for r in data)+"</table>"


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def main():
    rows = list(map(json.loads,(OUT/"raw.jsonl").read_text(encoding="utf8").splitlines()))
    stats = json.loads((OUT/"summary.json").read_text())
    assert len(rows)%10==0 and len(rows)==len(set(r["source_record_id"] for r in rows))
    assert stats["overall"]==summarize(rows)["overall"]
    expected = sample()
    errors = Counter()
    claims = 0
    for i,r in enumerate(rows):
        assert not r["interrupted"] and r["index"]==i
        assert r["expected"]==MAP.get(r["source_label"])
        assert all(r[k]==expected[i][k] for k in ("record_id","source_record_id","language","input_text","source_label"))
        assert bool(re.search("[\u0980-\u09ff]",r["input_text"]))==(i%10==9)
        aligned = [c for c in r["claims"] if normalized(c["text"])==normalized(expected[i]["reference_claim"])]
        assert r["predicted"]==(aligned[0]["label"] if len(aligned)==1 else None)
        for c in r["claims"]:
            if not c["label"]:
                errors[c.get("error")]+=1
                continue
            claims+=1
            items=[Evidence(**{k:v for k,v in e.items() if k!="Q"}) for e in c["evidence"]]
            assert all(e.Q==saved["Q"] for e,saved in zip(items,c["evidence"]))
            result=assess(c["components"],items)
            assert all(c[k]==result[k] for k in ("S_plus","S_minus","label"))
    overall = stats["overall"]
    sections = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>NewsProof | Live text benchmark</title>
<style>body{margin:3em auto;padding:0 4%;max-width:1100px;font:16px/1.55 system-ui;color:#102f35;background:#f6f8f8}
h1,h2{font-family:Georgia,serif}table{border-collapse:collapse;width:100%;background:white}
td,th{padding:.6em;text-align:left;border-bottom:1px solid #d2dddf}th{background:#123e49;color:white}
section{overflow:auto;margin:1em 0}p{max-width:86ch}details{padding:10px;border-bottom:1px solid #ddd}
summary{cursor:pointer}a{color:#126054}</style><h1>NewsProof · Live text benchmark</h1>''',
        f"<p>{len(rows)} distinct CSV sources · 90% original English and 10% translated Bangla · seed 42 · Cohere Command A and Serper</p>",
        "<p>Only a unique normalized match between an extracted claim and the input reference can count as a prediction. "
        "Accuracy is conditional on those matches. Coverage is scored rows divided by eligible inputs. "
        "The four-state analysis excludes unreviewed cherrypicking labels. The three-class analysis groups them, conflicting evidence and insufficient evidence under Uncertain.</p>"]
    groups={"All":overall,"English":stats["languages"]["en"],"Bangla translations":stats["languages"]["bn"]}
    for mode,title in [("four","Four-state evaluation"),("three","Three-class evaluation")]:
        sections.append("<h2>"+title+"</h2>")
        data=[]
        for name,g in groups.items():
            m=g[mode]
            data.append([name,g["records"],m["eligible"],m["classified"],m["classified"]-len(m["incorrect"]),
                         pct(m["coverage"]),pct(m["accuracy"]),pct(m["macro_f1"])])
        sections.append(table(["Language","Tested","Eligible","Scored","Correct","Coverage","Accuracy","Macro F1"],data))
        m=overall[mode]
        sections.append("<h3>Confusion matrix</h3>"+table(["Reference ↓ / Prediction →",*m["confusion"]],
            [[k,*v.values()] for k,v in m["confusion"].items()]))
        sections.append("<h3>Class performance</h3>"+table(["Reference","Precision","Recall","F1"],
            [[k,*[pct(x) for x in v.values()]] for k,v in m["per_class"].items()]))
    sections.append("<h2>Workflow outcomes</h2>"+table(["Outcome","Rows"],overall["statuses"].items()))
    sections.append(f"<p>Recomputed directional scores and decisions for {claims} extracted claims from saved evidence. "
                    f"Claim-level processing errors: {escape(str(dict(errors)))}. "
                    "Recomputation checks consistency only. Search snippets and model judgments may be incorrect. "
                    "These are text-only results. Translations have no independent annotations.</p>")
    sections.append("<h2>Individual outcomes</h2><input id='filter' placeholder='Filter by ID, text or status'>")
    for r in rows:
        desc=" · ".join([r["record_id"],r["language"],r["predicted"] or r["status"]])
        sections.append(f"<details><summary>{escape(desc)}</summary><p>{escape(r['input_text'])}</p>"
                        f"<p>Original label · {escape(r['source_label'])}</p>")
        for c in r["claims"]:
            sections.append(f"<p>{escape(c['text'])} · {escape(c['label'] or str(c.get('error')))} "
                            f"· Support {c.get('S_plus','—')} / Contradiction {c.get('S_minus','—')}</p>")
        sections.append("</details>")
    sections.append('''<script>document.querySelector('input').oninput=e=>document.querySelectorAll('details').forEach(d=>{d.hidden=!d.textContent.toLowerCase().includes(e.target.value.toLowerCase())})</script></html>''')
    (OUT/"report.html").write_text("\n".join(sections),encoding="utf8")
    with (OUT/"errors.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["record_id","language","category","reference","predicted","error"])
        for r in rows:
            if not r["predicted"] or r["predicted"]!=r["expected"]:
                category=r["status"] if not r["predicted"] else "incorrect" if r["expected"] else "mapping_review"
                w.writerow([r["record_id"],r["language"],category,r["source_label"],r["predicted"],r["error"]])
    with ZipFile(OUT/"NewsProof-live.zip","w",ZIP_DEFLATED) as z:
        for file in ["report.html","summary.json","records.csv","errors.csv","raw.jsonl","calls.log"]:
            z.write(OUT/file,file)
    print("Scored claims",claims,"Errors",errors)
    print("Outcomes",overall["statuses"])
    print("Attempts",stats["attempts"],"Outside groups",stats["outside_complete_groups"])
    for name,g in groups.items():
        for mode in ("four","three"):
            m=g[mode]
            print(name,mode,g["records"],m["eligible"],m["classified"],m["classified"]-len(m["incorrect"]),pct(m["accuracy"]),pct(m["macro_f1"]))
    print(overall["four"]["confusion"])


if __name__=="__main__":
    main()
