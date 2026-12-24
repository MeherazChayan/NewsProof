# Contextual verification V5

Set VERIFICATION_ARCHITECTURE=V5 in backend/.env and restart the API. Providers are
configured as in contextual-v4.md. The default is still V2. V4 is unchanged except
that an incomplete Cohere response now raises an error in every architecture.

1. Planning, search and ranking are the V4 code. The page reader is new. It opens results that share the claim's
   words and figures first, reads up to V3_PAGES pages in at most V5_PAGE_ATTEMPTS tries, reads PDFs with text, and
   skips social media pages. Pages that refuse access are not read.
2. One model call returns a verdict and citations. Each citation names a passage, a
   component, a direction, a basis (direct, inference, allegation,
   unreliable, silence) and a quote.
3. Code locates each quote in the original passage and stores its offsets. Whitespace,
   Unicode, quote-mark, dash and "20 th" differences are tolerated. Changed words, joined
   extracts and quotes that cut a word or number are rejected.
4. A supporting quote needs every number, percentage and month of its component, in the
   quote or elsewhere in the passage or title. A refuting quote may state other values,
   but a figure for a different year than the claim's figure is rejected.
5. Code derives the verdict, not the model. Supported needs a direct citation for every
   component. Contradicted needs one direct refutation of a component. Conflicting Evidence
   needs opposing citations from different pages. Search snippets and
   allegations never settle a claim. An inference counts only if the second call confirms it.
6. A second call checks the deciding quotes, without seeing their proposed direction, only
   when the model verdict differs from the cited evidence, passages disagree, or a quote is
   flagged for polarity, reference year, an approximate figure or a value outside its sentence.
7. Invalid or truncated output gets one retry that names the error (V3_RETRIES). If it fails
   again the claim is Unable to Assess, never Insufficient Evidence.

claims[] also carries model_verdict, first_label (before the second call), review_reasons and
invalid_citations. evidence[].answers[] carries quote, start, end, flags and rejection.

## Claude as the provider

Set these in backend/.env. Any V3, V4 or V5 architecture then uses Claude for its model calls.

    ASSESSMENT_URL=https://api.anthropic.com/v1/messages
    ASSESSMENT_MODEL=claude-opus-5-6
    ANTHROPIC_API_KEY=your key
    CLAUDE_EFFORT=medium

ASSESSMENT_KEY is never sent to Claude. Reranking still uses COHERE_API_KEY, or BM25 without one.
Refusals and incomplete output become Unable to Assess after one retry. No fallback model is used,
so every result comes from the model named in the run. To evaluate Claude without changing .env, add
--claude MODEL to freeze or run. Use a separate --out per model, and --evidence to share passages.

To find the cheapest setting that keeps accuracy, compare models and effort levels on saved evidence:

    python verdict_eval.py sweep --master MASTER --out benchmark25/claude --evidence benchmark25/paired/evidence.jsonl --claims benchmark25/paired/claims.csv --max-usd 5

It picks the cheapest setting within one correct answer of the best that adds no wrong decisive verdicts.
On 25 claims a gap of a few answers can be chance, so confirm the choice on more development claims.

## Evaluation

Run from backend/. Set MASTER to the path of newsproof_master.csv.

    python verdict_eval.py split  --master MASTER --out ../experiments/v5-heldout --exclude USED.csv
    python verdict_eval.py freeze --master MASTER --out ../experiments/v5-heldout
    python verdict_eval.py run    --master MASTER --out ../experiments/v5-heldout
    python verdict_eval.py score  --master MASTER --out ../experiments/v5-heldout

Add --retrieval v5 to freeze to use the V5 page reader, as the app does. V5_RERANK_INTERVAL
paces reranking for Cohere trial keys, so do not run two freezes at once.

For the 25 development claims use another --out and pass --claims FILE.csv (a CSV with
record_id) to freeze and score. To reuse the saved V4 run instead of freeze, extract the artifact
bundle to backend/benchmark25/import and run:

    python import25.py benchmark25/import benchmark25/paired
    python verdict_eval.py run   --master MASTER --out benchmark25/paired
    python verdict_eval.py score --master MASTER --out benchmark25/paired --claims benchmark25/paired/claims.csv

freeze removes known fact-check sites, fact-check URLs and the claim's own annotation article,
and flags remaining passages that read like a fact check. Both arms then use the same evidence.
A spent quota stops the run without recording a failure. Repeat the command to resume.

Before scoring, set conflict_review to "genuine" in split.csv for real conflicts. Other
conflict or cherry-picked rows stay unscored. After scoring, fill justified (y or n) in
citation_audit.csv and score again to get citation correctness.

## Limits

- The number check does not accept rounding ("about 92" for 91.9) and does not convert units.
- Both calls use the same model, so they can share errors.
- Negation detection is a word list. It only sends quotes to the second call, never rejects.
