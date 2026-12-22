"""Generate an offline report from system_check.py and pytest's JUnit XML."""
import csv
import hashlib
import json
from collections import Counter
from html import escape
from xml.etree import ElementTree

from system_check import MODES, dataset, out, read


def reason(r):
    if r["missing_images"]:
        return f'{r["missing_images"]} missing image(s)'
    if r["status"] == "Unable to Assess":
        return ", ".join(sorted(set(c.get("error") or "" for c in r["claims"]))) or str(r["error"])
    if r["status"] == "inaccessible":
        code = r.get("metadata", {}).get("http_status")
        return (f"HTTP {code} · " if code else "") + r["limitations"][-1]
    if r["status"] == "No Checkable Claim":
        return "Local rules extracted no claims"
    return str(r["error"] or "")


def table(head, lines):
    return "<table><thead><tr>" + "".join(f"<th>{escape(k)}</th>" for k in head) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in line) + "</tr>" for line in lines) + "</tbody></table>"


def main():
    with dataset.open(encoding="utf-8-sig",newline="") as f:
        inputs = list(csv.DictReader(f))
    results = read()
    assert set(results) == {x["record_id"] for x in inputs}
    stats = json.loads((out/"summary.json").read_text())
    assert hashlib.sha256(dataset.read_bytes()).hexdigest() == stats["dataset_sha256"]
    records = []
    for row in inputs:
        r = results[row["record_id"]]
        assert all(r[k] == row[k] for k in ("source_record_id","content_type","source_label"))
        assert not r["predicted"] and not any(c["label"] for c in r["claims"])
        records.append([r["record_id"],r["content_type"],r["source_label"],r["status"],len(r["claims"]),
                        "Yes" if r["matched"] else "No",reason(r),round(r["seconds"],3)])
    counts = []
    for field in (1,2):
        for name in dict.fromkeys(x[field] for x in records):
            group = [x for x in records if x[field]==name]
            c = Counter(x[3] for x in group)
            counts.append([name,len(group),c["Unable to Assess"],c["No Checkable Claim"],
                           c["inaccessible"],c["failed"],sum(x[5]=="Yes" for x in group),c["classified"]])
    head = ["Category","Rows","Unable to assess","No claim","Unavailable input","Request failed","Exact match","Predictions"]
    with (out/"categories.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(head)
        w.writerows(counts)
    testcounts = {}
    for case in ElementTree.parse(out/"tests.xml").iter("testcase"):
        key = case.get("classname").split(".")[-1]
        c = testcounts.setdefault(key, Counter())
        c["pass" if len(case)==0 else "other"] += 1
    tests = table(["Test module","Passed","Failed or skipped"],[[k,v["pass"],v["other"]] for k,v in sorted(testcounts.items())])
    body = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NewsProof | System test</title><style>
body{margin:auto;padding:4vw;max-width:1150px;font:16px/1.55 system-ui;color:#172f2b;background:#f5f7f3}
h1{font:600 40px Georgia;margin:6px 0}h2{font:600 25px Georgia;margin-top:32px}
section{padding:18px;background:white;border:1px solid #dce4de;border-radius:12px;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:10px;text-align:left;border-bottom:1px solid #dae6e0}
th{color:#266451}strong{color:#89400c}input,select,button{font:inherit;padding:8px;margin:4px;border:1px solid #80998f;border-radius:6px;background:white}
button{cursor:pointer}small{letter-spacing:2px}p{max-width:90ch}a{color:#11694d}td:first-child{overflow-wrap:anywhere}
</style><small>NEWSPROOF / AUTOMATED SYSTEM TEST</small><h1>7,068 records checked</h1>
<p><strong>No factual predictions. Accuracy, precision, recall and F1 are undefined.</strong>
Search and assessment services were unconfigured. The image files were absent.
The run used isolated FastAPI test clients, local extraction rules, SQLite and fast URL fetching with a 30-second timeout.</p>
<h2>Input type</h2><section>""" + table(head,counts[:3]) + """</section>
<h2>Dataset reference label</h2><section>""" + table(head,counts[3:]) + """</section>
<p>Both tables describe the same 7,068 rows from 4,513 source IDs. Exact match counts one unique extracted claim matching the normalized reference text. This measures extraction alignment only. Unavailable inputs include missing files and pages without a usable article. A missing claim reflects the local extractor's output.</p>
<h2>Record explorer</h2><section><input id="q" placeholder="Search ID or failure reason"><select id="mode"><option value="">All input types</option></select><select id="label"><option value="">All reference labels</option></select><select id="status"><option value="">All outcomes</option></select>
<p><button id="prev">Previous</button><button id="next">Next</button> <span id="counter"></span></p>
<table><thead><tr><th>Record ID</th><th>Type</th><th>Reference label</th><th>Outcome</th><th>Claims</th><th>Match</th><th>Detail</th><th>Seconds</th></tr></thead><tbody id="items"></tbody></table></section>
<h2>Backend tests</h2><section>""" + tests + """</section>
<p>Controlled tests use fixtures. Their pass rate does not measure factual accuracy on real inputs.</p>
<a href="records.csv">Per-record CSV</a> · <a href="categories.csv">Category CSV</a> · <a href="summary.json">Metrics JSON</a>
<script>const rows=""" + json.dumps(records,ensure_ascii=True).replace("<","\\u003c") + """;
const el=id=>document.getElementById(id), filters=['mode','label','status'].map(el);
let page=0;
filters.forEach((f,i)=>{for(const val of new Set(rows.map(r=>r[i+1])))f.add(new Option(val,val))});
function render(){
const data=rows.filter(r=>filters.every((f,i)=>!f.value||f.value===r[i+1])&&r.join(' ').toLowerCase().includes(el('q').value.toLowerCase()));
const start=25*page;
el('counter').textContent=data.length?(start+1)+'–'+Math.min(start+25,data.length)+' of '+data.length:'No matching records';
el('prev').disabled=page===0;el('next').disabled=start+25>=data.length;
el('items').replaceChildren();
for(const row of data.slice(start,start+25)){const tr=el('items').insertRow();for(const cell of row)tr.insertCell().textContent=cell}}
for(const f of [...filters,el('q')])f.oninput=()=>{page=0;render()};
el('prev').onclick=()=>{page--;render()};el('next').onclick=()=>{page++;render()};render()</script></html>"""
    (out/"report.html").write_text(body,encoding="utf8")
    print(counts)
    print(testcounts)


if __name__ == "__main__":
    main()
