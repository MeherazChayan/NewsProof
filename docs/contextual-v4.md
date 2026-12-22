# Contextual verification V4

Set VERIFICATION_ARCHITECTURE=V4 in backend/.env and restart the API. V2, V3-A
and V3-B remain available. The default for unconfigured installations is V2.
The report API selects the architecture for both direct and extracted claims.
The older development.py comparison still targets V2 and V3.

Use SERPER_API_KEY for search. For Cohere set ASSESSMENT_URL=https://api.cohere.com/v2/chat,
ASSESSMENT_MODEL=command-a-03-2025 and set ASSESSMENT_KEY and COHERE_API_KEY
to the same secret in the ignored environment file. Only send data approved for
these providers. Cohere reranking receives claim text, questions and public excerpts.
An empty V4_RERANK_MODEL disables semantic reranking.

1. Reuse V3 span extraction, decomposition and checked Bangla translation.
2. Search for questions, challenges, records and selected fact-check sites within
   the shared V3 query and page limits. BM25 ranks paragraphs per question and
   component. Cohere reranks up to 32 candidates. Keep up to two excerpts per page.
3. Generate quoted answers and separately rate original passages with the same
   model. Validate indices and quotes. Filter component assignments by agreement,
   quantities, percentage units and selected year constraints. Discard inferred
   chains. Apply V3-A sufficiency and deduplication. A second search can address
   a remaining gap within the budget. Provenance and votes stay separate.
4. Inspect claims[].evidence[].answers for quotes and exclusions. A quote passing
   checks still needs sufficient evidence quality to determine the verdict.

For evaluation set V4_FACT_CHECKS=false to omit targeted searches and filter the
listed domains. This cannot eliminate all label leakage. Audit retrieved articles,
use unseen source IDs and report failures, coverage, accuracy and macro F1.
Session.compare(plan, reference=passages) bypasses live retrieval for diagnostics.
Reference passages must contain a question, newline and answer, without verdicts.
The two model calls can share errors. No separately trained NLI model or persistent
vector index is included. Single-claim smoke checks do not estimate accuracy.
