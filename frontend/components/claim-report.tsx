"use client";

import { useState } from "react";
import Link from "next/link";
import { request } from "@/lib/api";
import type { VerificationResult } from "@/lib/types";

type Evidence = {
  direction: number; passage: string; url: string; origin: string;
  R?: number; A?: number; T?: number; D?: number; Q?: number; G?: number; kind?:string; published?:string; retrieved_at?:string; title?:string; item_id?:number;
  answers?: {question?:number; statement?:string; basis?:string; answer:string; quote:string; rejection:string}[];
  reasons: Record<string,string>;
};
type Claim = {
  text: string; status: string; error?: string; label: string | null;
  S_plus: number | null; S_minus: number | null; evidence: Evidence[];
  questions?:string[]; queries?:string[]; english?:string; chains?:{justification:string}[]; missing_support?: string[]; community: {count:number; agreement:number|null};
  feedback: {comment:string|null;source:string|null}[];
};
type Report = {
  architecture?:string; direct_claim?:boolean; submitted:string; text:string; context:string; parent_id?:string; revisions:string[];
  status:string; assessed_at:string; language:string; claims:Claim[];
  metadata:object; limitations:string[]; provenance:Record<string,string>;
};

const input = "w-full rounded-xl border border-black/20 p-3";
const button = "rounded-full bg-pine px-5 py-2 text-white disabled:opacity-50";
const fields = {P:"Publisher identity", publisher:"Publisher", S:"Signature", H_hash:"Trusted hash",
  M:"Metadata", I:"Integrity records", sha256:"SHA-256", authenticity:"Media authenticity"};

function Sources({claim, direction, title}:{claim:Claim;direction:number;title:string}) {
  const items = claim.evidence.filter(e=>e.direction===direction);
  if (!direction && !items.length) return null;
  return <section className="space-y-3">
    <h3 className="font-semibold">{title} {direction !== 0 && <span>· {(direction===1 ? claim.S_plus : claim.S_minus) ?? "—"} / 2</span>}</h3>
    {!items.length && <p className="text-sm">{claim.error ? "Unavailable" : "No passages found"}</p>}
    {items.map((e,i)=><article key={i} className="space-y-2 rounded-xl bg-black/5 p-4 text-sm">
      <p>{e.kind} {e.title} {e.published}</p>{e.retrieved_at && <p>Retrieved {e.retrieved_at}</p>}<blockquote>{e.passage}</blockquote>
      {e.answers?.map((a,j)=><div key={j} className="border-l-2 border-pine pl-3">
        <p className="font-semibold">{a.statement ?? claim.questions?.[a.question ?? -1]}</p>
        {a.rejection ? <p>Excluded from verdict ? {a.rejection}</p> :
          <><p>{a.answer}</p><q>{a.quote}</q></>}
        {a.basis && a.basis !== "direct" && <p>Too weak to settle the claim: {a.basis}</p>}
      </div>)}
      <a className="underline" href={e.url} target="_blank" rel="noreferrer">{e.url}</a>
      <p>Origin · {e.origin}</p>
      {e.R !== undefined && <details><summary>{e.Q===undefined ? "Eligibility "+e.G : "Quality "+e.Q} · R {e.R} · A {e.A} · T {e.T} · D {e.D}</summary>
        {Object.entries(e.reasons).map(([k,v])=><p key={k}><b>{k}</b> {v}</p>)}
      </details>}
    </article>)}
  </section>;
}

export function ClaimReport({initial}:{initial:VerificationResult}) {
  const [result, setResult] = useState(initial);
  const [busy,setBusy] = useState(false);
  const [message,setMessage] = useState("");
  const r = result.analysis_report as Report;
  async function send(path:string, body:object) {
    setBusy(true);
    setMessage("");
    try {
      const next = await request<VerificationResult>("/results/"+result.job_id+path,{method:"POST",body:JSON.stringify(body)});
      if (next.job_id !== result.job_id) window.location.assign("/results/"+next.job_id);
      else {setResult(next);setMessage("Feedback saved");}
    } catch(e) {setMessage(String(e));}
    finally {setBusy(false);}
  }
  return <main className="report-page space-y-6 break-words">
    <nav className="no-print flex justify-between"><Link href="/">New verification</Link>
      <button onClick={()=>window.print()}>Print or save PDF</button><Link href="/history">History</Link></nav>
    <header className="panel space-y-3 p-6">
      <p className="text-sm uppercase tracking-widest">{result.input_type} · {r.language} · {r.status} · {r.architecture || "V2"} · {r.direct_claim ? "Direct claim" : "Full workflow"}</p>
      <h1 className="font-display text-4xl">Claim report</h1>
      <p>{new Date(r.assessed_at).toLocaleString()} · {r.claims.length} claims</p>
      <details><summary>Original submission</summary><p className="whitespace-pre-wrap">{r.submitted}</p></details>
      <details><summary>Extraction metadata</summary><pre className="whitespace-pre-wrap text-xs">{JSON.stringify(r.metadata,null,2)}</pre></details>
      <details open={!r.claims.length}><summary>Inspect or correct extracted text and transcript</summary>
        <form className="mt-4 space-y-3" onSubmit={e=>{e.preventDefault();void send("/revisions",Object.fromEntries(new FormData(e.currentTarget)));}}>
          <textarea aria-label="Extracted text" className={input} name="text" defaultValue={r.text} rows={7} required/>
          <textarea aria-label="Additional context" className={input} name="context" placeholder="Additional context" defaultValue={r.context}/>
          <button disabled={busy} className={button+" no-print"}>Verify a new version</button>
        </form>
      </details>
      {r.parent_id && <Link className="underline" href={`/results/${r.parent_id}`}>Previous version</Link>}
      {r.revisions.map((id,i)=><Link className="ml-3 underline" key={id} href={`/results/${id}`}>Revision {i+1}</Link>)}
      <h2 className="font-semibold">Limitations</h2>{r.limitations.map((v,i)=><p key={i} className="text-sm">{v}</p>)}
    </header>
    {r.claims.map((c,i)=><article key={i} className="panel space-y-5 p-6">
      <p className="font-semibold text-pine">Claim {i+1} · {c.label || c.status}</p>
      <h2 className="font-display text-2xl">{c.text}</h2>
      {c.english && <p>English retrieval translation · {c.english}</p>}
      {c.queries && <details><summary>Verification questions and searches</summary>{[...(c.questions||[]),...c.queries].map((q,j)=><p key={j}>{q}</p>)}</details>}
      {c.chains?.map((chain,j)=><p key={j}>Joint evidence · {chain.justification}</p>)}
      {c.error && <p role="alert">{c.error}</p>}
      <div className="grid gap-5 md:grid-cols-2">
        <Sources claim={c} direction={1} title="Supporting evidence"/>
        <Sources claim={c} direction={-1} title="Contradicting evidence"/>
      </div>
      <Sources claim={c} direction={0} title="Unresolved sources"/>
      {!!c.missing_support?.length && <p>Still needs strong support · {c.missing_support.join(" · ")}</p>}
      <section className="space-y-3 border-t pt-4">
        <h3 className="font-semibold">{c.community.agreement === null ? "Community Feedback Unavailable" : c.community.agreement.toFixed(1)+"% agreement"} · {c.community.count} votes</h3>
        {c.feedback.map((f,j)=><p key={j}>{f.comment} {f.source && <a href={f.source} rel="nofollow noreferrer" className="underline">Unreviewed link · {f.source}</a>}</p>)}
        <form className="no-print space-y-2" onSubmit={e=>{
          e.preventDefault();
          const data = new FormData(e.currentTarget);
          const participant = data.get("code") || localStorage.getItem("np-participant") || crypto.randomUUID();
          if (!data.get("code")) localStorage.setItem("np-participant",String(participant));
          e.currentTarget.reset();
          void send("/claims/"+i+"/feedback",{participant,comment:data.get("comment"),source:data.get("source")||null,
            vote:data.get("vote")===null ? null : data.get("vote")==="yes"});
        }}>
          <label><input type="radio" name="vote" value="yes"/> Agree</label>
          <label className="ml-6"><input type="radio" name="vote" value="no"/> Disagree</label>
          <input name="code" type="password" className={input} placeholder="Participant code (enrolled studies only)" aria-label="Participant code"/>
          <input name="comment" className={input} placeholder="Comment" aria-label="Comment"/>
          <input type="url" name="source" className={input} placeholder="External evidence URL" aria-label="External evidence URL"/>
          <button className={button} disabled={busy}>Submit feedback</button>
        </form>
      </section>
    </article>)}
    <section className="panel space-y-3 p-6">
      <h2 className="font-display text-2xl">Original content provenance</h2>
      {Object.entries(fields).map(([k,title])=>r.provenance[k] && <p key={k}>{title} · {r.provenance[k]}</p>)}
      <details><summary>Audit history</summary><pre className="whitespace-pre-wrap text-xs">{JSON.stringify(result.audit_trail,null,2)}</pre></details>
    </section>
    {(busy||message) && <p role="status" className="sticky bottom-4 rounded-xl bg-ink p-4 text-white">{busy?"Processing…":message}</p>}
  </main>;
}
