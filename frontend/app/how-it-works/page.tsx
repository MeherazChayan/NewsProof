import Link from "next/link";

const sections = [
  {title:"Claim decisions", body:"Strong evidence establishing every required fact gives Supported. Strong evidence disproving a required fact gives Contradicted. Both together give Conflicting Evidence. Otherwise the result is Insufficient Evidence."},
  {title:"Reading sources", body:"Relevance, source reliability, contextual consistency and directness each range from 0 to 2. The lowest rating sets passage quality. Repetition adds no weight."},
  {title:"Provenance and feedback", body:"Publisher records describe the original content. Community agreement counts one vote per participant. Neither changes a factual label."},
  {title:"When a check stops", body:"No Checkable Claim means extraction found no suitable assertion. Unable to Assess means a processing step failed. Review the transcript and verify a correction as a new version."}
];

export default function HowItWorksPage() {
  return (
    <main className="space-y-6">
      <div className="flex items-start justify-between gap-4">
        <div>
          <p className="text-sm uppercase tracking-[0.3em] text-black/60">How It Works</p>
          <h1 className="mt-3 font-display text-4xl">Simple checks, clearer proof, and readable reports.</h1>
          <p className="mt-3 max-w-3xl text-sm text-black/70">
            NewsProof is designed to help everyday readers understand what was checked, what evidence was found,
            and where provenance fits into the picture without asking you to learn internal jargon first.
          </p>
        </div>
        <Link className="text-sm text-black/70 hover:text-black" href="/">
          Back home
        </Link>
      </div>

      <section className="grid gap-4 md:grid-cols-2">
        {sections.map((section) => (
          <article key={section.title} className="panel p-6">
            <h2 className="font-display text-2xl">{section.title}</h2>
            <p className="mt-3 text-sm leading-7 text-black/70">{section.body}</p>
          </article>
        ))}
      </section>

      <section className="panel p-6">
        <h2 className="font-display text-2xl">Where provenance lives now</h2>
        <p className="mt-3 max-w-3xl text-sm leading-7 text-black/70">
          Provenance is still part of NewsProof, but it now appears where it is most useful: inside report details,
          proof records, and deeper verification views rather than as a primary homepage action.
        </p>
        <div className="mt-5 flex gap-3 text-sm">
          <Link className="rounded-full bg-ink px-4 py-2 text-white" href="/history">
            Verification history
          </Link>
          <Link className="rounded-full border border-black/10 px-4 py-2" href="/provenance">
            Advanced provenance tools
          </Link>
        </div>
      </section>
    </main>
  );
}
