# NewsProof · DIS claim verification

See the [V3 architecture, budgets and reproduction guide](docs/contextual-v3.md) and [development results](experiments/development/RESULTS.md). V2 remains the default. Set VERIFICATION_ARCHITECTURE to V3-A or V3-B to opt in. The descriptions below document V2 unless otherwise stated.

NewsProof accepts English and Bangla text, URLs, images, audio and video. Each assertion gets its own contextual decision. The original submission has separate provenance findings. Each claim in each version has its own community responses. There is no article-level verdict or combined percentage.

## Start locally

Use Docker Compose with PostgreSQL 16, Redis 7, Python 3.12 and the Next.js frontend. From the repository root in PowerShell, create a configuration if needed.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
# Configure the services below before using real submissions.
docker compose up --build
```

The backend startup script waits for PostgreSQL and runs Alembic. Open http://localhost:3000 and http://localhost:8000/docs. Load the extension directory as an unpacked browser extension. The popup links to the full claim report.

For native development, supply PostgreSQL and Redis connection strings for your host. Install FFmpeg with ffprobe and Tesseract with eng and ben language data on PATH. The first transcription can download faster-whisper model weights. Use separate terminals for the two servers.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
Set-Location backend
# Settings reads .env from the working directory. Use backend/.env or exported variables for native execution.
../.venv/Scripts/python.exe -m alembic upgrade head
../.venv/Scripts/python.exe -m uvicorn app.main:app --port 8000
```

```powershell
Set-Location frontend
npm ci
npm run dev
```

### Configuration

- For Google results with a new account, sign up at [Serper](https://serper.dev/), then set SERPER_API_KEY in backend/.env for native execution or the root .env for Compose. Restart the API. Serper is a third-party provider with 2,500 introductory queries. Each extracted claim sends one search request. Check your remaining credits before batch runs. The first configured provider wins in this order ? Brave (BRAVE_SEARCH_API_KEY), existing Google Custom Search accounts (GOOGLE_PROGRAMMABLE_SEARCH_API_KEY and GOOGLE_PROGRAMMABLE_SEARCH_ENGINE_ID), then Serper. No automatic retry or provider switch occurs after a failure. Search absence, authentication failure and network errors remain operational failures.
- Set ASSESSMENT_URL to a full chat-completions endpoint accepting JSON object output, ASSESSMENT_MODEL to a specific model revision, and ASSESSMENT_KEY if required. The model extracts atomic claims and necessary components, then judges retrieved passages separately for each claim. Without an endpoint, local sentence and verb rules provide limited extraction. Retrieved passages still require an assessor. Missing or malformed assessments fail closed. A successful search with zero hits yields Insufficient Evidence.
- DATABASE_URL, REDIS_URL, UPLOAD_DIR, FASTER_WHISPER_MODEL_SIZE and upload limits are defined in backend/app/config.py. Redis supports rate limiting. Processing runs in the API request, with blocking media work offloaded to a thread. There is no Redis task worker.
- The registry can contain untrusted entries. Set TRUSTED_RECORDS to a JSON object keyed by content record ID. Pin each independently verified snapshot with the exact fields publisher (name), key (active Ed25519 public key in base64, or null), digest (lowercase SHA-256), url and title (including nulls). Use only reviewed publisher/key associations. A matching registry entry alone confers no trust. Protect registry administration separately. PLATFORM_SIGNING_PRIVATE_KEY_B64 is for platform manifests and does not establish publisher identity.
- By default a participant UUID is stored in browser local storage. Clearing storage or changing devices can bypass anonymous identity. For a controlled study issue one secret UUID per enrolled participant, set PARTICIPANT_HASHES to a JSON list of SHA-256 hex digests of the 16 UUID bytes, and use the participant code field. A nonempty list restricts contributions to enrolled codes. Use HTTPS. The service cannot establish real-world uniqueness independently.
- Use a private deployment. Existing history and registry endpoints have no general login barrier. Restrict access, URL-fetch egress and upload retention before exposing the service. Submissions and extracted claims can be sent to model and search providers. Budget for one extraction call per document, up to one search and one assessment call per claim, plus media processing. Check provider usage and billing during a live pilot.

## Architecture and API changes

The original repository already included FastAPI, SQLAlchemy/PostgreSQL, Alembic, local upload storage, a publisher/key registry, Ed25519 helpers, hash-linked audit events, Next.js, the extension and extraction tools. The previous scoring.py weights, penalties and thresholds and modality-specific pipelines in verification.py are bypassed by new submissions. Historical reports and legacy utilities remain available. The [archived README](docs/legacy-README.md) describes that earlier implementation only.

Migration 20261222_0015 adds the Processed job status, a parent job foreign key and a claim feedback table with a unique job, claim index and participant constraint. Back up the database before migrating. Downgrading drops feedback and parent links. The PostgreSQL enum value remains.

- POST /api/v1/verify/{text,url,image,audio,video} retains the input formats. Images accept a file and repeated additional parts plus caption_or_claim. Original UTF-8 text, downloaded response bodies and uploaded files are preserved. Media processing uses OCR, sampled video frames, speech transcription and metadata. A caption can remain checkable if OCR fails. Limitations identify missing channels.
- GET /api/v1/results/{job_id} returns analysis_report.version dis-1 with submitted content, extraction, context, language, metadata, per-claim results, limitations, usage, timestamp, provenance and revision links. Processed means the request finished. No Checkable Claim and Unable to Assess are operational outcomes. Failed claims have null labels and scores. Other claims can still be assessed.
- POST /api/v1/results/{job_id}/revisions accepts text and context. Each revision creates a new job with independent claims and feedback. Its provenance belongs to the original submission. Follow parent_id and revisions to navigate. The original remains unchanged.
- POST /api/v1/results/{job_id}/claims/{index}/feedback accepts participant (UUID), optional boolean vote, comment and HTTP(S) source. Indices start at zero. A second vote returns 409. A participant may update their comment or source without voting again. Unreviewed links remain separate from retrieval. Agreement equals 100 times true votes divided by eligible votes. No votes returns null and the UI displays Community Feedback Unavailable.

### Decision semantics

backend/app/services/contextual.py binds model assessments to the actual search passages and URLs by position. The model supplies direction, underlying origin, reasons, necessary component indices and any conclusively disproved components. The rubric rates relevance, reliability, contextual consistency and directness from 0 to 2. These are ordinal values. backend/app/services/decision.py takes the minimum and evaluates each direction independently.

Strong support requires coverage of all necessary components by quality-2 passages. Strong contradiction requires decisive falsification of at least one necessary component at quality 2. Otherwise any materially established evidence at quality 1 or above gives 1. The rest give 0. Component union makes repeated facts idempotent. No number of partial passages promotes a score to 2. Attribution, component selection, context compatibility and syndicated origin recognition depend on model quality. Search snippets can omit critical context. Human review is recommended.

| Support / contradiction | 0 | 1 | 2 |
|---|---|---|---|
| 0 | Insufficient Evidence | Insufficient Evidence | Contradicted |
| 1 | Insufficient Evidence | Insufficient Evidence | Contradicted |
| 2 | Supported | Supported | Conflicting Evidence |

Provenance checks the original UTF-8 text or response/upload bytes. Ed25519 verifies the ASCII hex digest. URL references are looked up by submitted URL. Other inputs use digest lookup, so an unrecognized file has unavailable reference status. Metadata comparison currently uses the pinned title. Integrity consistency covers the reference hash and signature. Multi-image submissions retain each fingerprint in metadata without a bundle signature. No AI detection or forensic authenticity verdict is claimed. Missing provenance is neutral.

## Validation

From backend with the virtual environment above, run the focused tests first.

```powershell
../.venv/Scripts/python.exe -m pytest tests/test_dis.py tests/test_api.py tests/test_crypto.py tests/test_claim_pipeline.py tests/test_evaluation.py -q
../.venv/Scripts/python.exe -m pytest -q
```

From frontend run `npx tsc --noEmit --incremental false` and `npm test -- --runInBand`.

Local validation used Python 3.12, SQLite, mocked external services and Node 22. The 136 focused tests passed, including all 108 combinations of nine score pairs, three integrity conditions and four community conditions. The full backend suite had 283 passes and 13 failures in test_layers.py. All 13 also failed at baseline 8e96b18 and concern old similarity, corroboration, consensus, audio and text analysis expectations. One additional baseline failure was fixed by reading JSON-LD before script removal. TypeScript and two Jest tests passed. PostgreSQL migration SQL was generated offline. Docker, a live PostgreSQL migration, real OCR and transcription, browser interaction and a configured model/search run remain unverified.

## Evaluation

The supplied newsproof_master.csv contains 3,568 text, 2,555 URL and 945 image-and-text records, covering 4,513 source_record_id values. SHA-256 is 3dd45e3727d6d00621b4671d510558e8e4b96128960996aba2d398a0f5a97b8a. Audio and video are excluded. With a running API, run from backend using fresh output directories.

```powershell
../.venv/Scripts/python.exe evaluate.py ../../newsproof_master.csv --pilot 1 --out pilot-live --config deployment-revision
# Only after reviewing pilot coverage, privacy, availability, usage, latency and billing
../.venv/Scripts/python.exe evaluate.py ../../newsproof_master.csv --full --assets ../../ --out benchmark-live --config deployment-revision
```

Use --api to change the server origin. --assets must contain the images directory. --pilot selects the first N records per modality in CSV order. --config identifies the exact deployment without secrets. External web results may change. Preserve raw.jsonl, summary.json and errors.jsonl for each run. Raw output includes all extracted claims, scores, evidence, model, reported usage and timing. Cost is null unless determined separately from provider billing. Errors include failed workflows, inaccessible assets, mapping reviews and incorrect predictions. Summary matrices use truth rows and prediction columns. Accuracy is conditional on aligned classifications. Undefined ratios are null. Macro F1 averages defined class F1 values. Workflow completion uses all attempted rows. Overall evaluation selects one representation per source in fixed text, URL, image order and breaks ties by record ID, regardless of outcome. Modality metrics group separately and should not be pooled as independent observations.

Only input_text, input_url or referenced image files with input_text are submitted. Reference claims are compared locally after retrieval using normalized exact matching. Ambiguous, compound or paraphrased matches need review. No article-level result is inferred. Supply --reviews with a JSON object keyed by record_id. An optional claim field selects the exact returned claim after manual correspondence review. An optional label field adjudicates ambiguous ground truth. Freeze reviews independently of predictions.

Supported maps to Supported, Refuted to Contradicted and Not Enough Evidence to Insufficient Evidence. The 352 Conflicting Evidence/Cherrypicking rows mix two concepts. Selective omission alone cannot establish sufficient opposing evidence. Unreviewed rows are excluded from four-state metrics and grouped under Uncertain for the three-class sensitivity analysis. Both system uncertainty states collapse to Uncertain there. Raw predictions remain unchanged.

### Pilot outcome

The local SQLite API pilot attempted one row per modality. Text failed because search was unconfigured and the extracted fragment lacked a unique reference match. The Facebook URL returned no usable article. The referenced JPEG was absent. Completion was 0/3, mean elapsed time 1.066 seconds per attempted row including the missing file. No model or paid search calls were observed. Live cost and classification accuracy are unknown. The full benchmark has not run. Obtain the image tree, configure retrieval and assessment, verify access and alignment, and repeat the pilot before allocating a full-run budget.
