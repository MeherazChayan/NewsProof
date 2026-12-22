# NewsProof development comparison

**Keep V2 as the operational default. Keep V3-A and V3-B experimental.** Neither new option demonstrated an accuracy gain in this small check. The sample is too small to rank architectures reliably or support publication-level estimates. Do not freeze an architecture for a final evaluation yet.

## Study design

The V2 snapshot was saved before any edits. The 410 prior text records are development data. The new study used four distinct AVeriTeC claims, one per source category, each in English and translated Bangla. No natural Bangla dataset was tested. No final holdout was run. Each architecture used the same local Qwen3 4B Q4_K_M model, temperature 0, seed 42, through Ollama 0.40.25. The old 410-row Cohere outcome is historical and is not a matched control for this run. Archived V2 code and results are in baselines/v2/v2.zip. The paired comparison reran V2 with local inference. Its prompt and minimum decision logic were preserved, with structured output length constraints and search caching for the local adapter.

The study has 64 output rows, not 64 independent observations. The two V3 options share each evidence pool and assessment. All 24 paired A/B outputs were checked for identical underlying evidence, criteria and component attribution. No decision differed between A and B in this study. The functional suite separately shows cases in which complementary evidence changes a decision.

## Primary four-state results

Each language row represents four attempts and three eligible labels. One ambiguous source label per language was reserved for review. Ratios below show correct / scored, scored / eligible, and correct / attempted. The majority forecast Contradicted is correct on 1/3 eligible examples per language. For the three-class sensitivity analysis it is correct on 1/4. This baseline was fixed from the 410 development rows.

| Inputs | Mode | Method | English accuracy | Translated Bangla accuracy | Coverage per language | Correct per attempt EN / BN |
|---|---|---|---|---|---|---|
| Live | Workflow | V2 | 1/3 | 1/3 | 3/3 | 1/4 · 1/4 |
| Live | Workflow | V3-A and V3-B each | 0/3 | 0/3 | 3/3 | 0/4 · 0/4 |
| Live | Direct | V2 | 0/2 | 1/2 | 2/3 | 0/4 · 1/4 |
| Live | Direct | V3-A and V3-B each | 0/3 | 1/3 | 3/3 | 0/4 · 1/4 |
| Annotated | Direct | V3-A and V3-B each | 1/2 | 1/2 | 2/3 | 1/4 · 1/4 |

For the full workflow, three-class accuracy was 2/4 per language for V2 and 1/4 per language for both V3 options. Workflow processing completed for 4/4 per language across all three. Normalized alignment was 4/4 in each workflow group. V2 preserved 4/4 English and 0/4 Bangla strings exactly, while both V3 variants preserved 4/4 in both languages. Exact preservation alone says little about the fidelity of model-selected components.

See comparison.csv for conditional accuracy, macro F1, majority comparison, timings, failures, completion and denominators. metrics.json includes class precision, recall, F1, confusion matrices, TP, prediction and actual counts and the number of defined classes. No four-state ground-truth example of Conflicting Evidence was available. Macro F1 ignores undefined ratios. results.csv lists every attempt. details.json contains the submitted content, ratings and evidence. errors.csv includes unsuccessful and unscored cases as well as limitations on successful ones.

## What went wrong

* The historical V2 audit identified 124 multiple-claim cases and 23 single-claim cases among 147 alignment reviews. Splitting and paraphrase require separate review. These are not 147 proven extraction errors. Fourteen inputs returned no claims. V2 did not log intermediate query alternatives. Its original claim-as-query design provided no targeted disconfirmation step.
* Of 78 missed refutations, 60 had no negative item at all and 61 had negative strength zero. Of 348 passages in those records, 201 had relevance zero. Across the 41 translated rows, 199/256 passages received zero relevance. These are model ratings, not independent judgments of irrelevance. There were four zero-hit searches in the original workflow. The original 9 rejected claims retained only ValueError. Their exact cause cannot be recovered. Replaying the decision rule showed zero label mismatches among 572 rated claims.
* The initial local planner repeated queries and sometimes omitted translation. It was replaced with separate span selection, planning and translation verification, and explicit correction queries. First-attempt files and calls were retained. A subsequent pass allowed a military biography to establish an unrelated ownership component and an unrelated phone story to contradict a legal claim. The final pass checks overlap with material terms, seeks a correction for the full assertion and prioritizes missing components. This conservative check can miss paraphrases, isolated short answers or cross-language support. It does not establish entailment. The first complete V3 workflow pass scored 2/3 EN and 0/3 BN, compared with 0/3 and 0/3 after correction. The retrieval queries also changed, so this is not a single-variable ablation. The less favorable corrected results are retained.
* The final V3 workflow used original pages where possible. It logged 13 EN and 9 BN failed page attempts across four records per language. Other pages or excerpts were still available. The English refutation case retained snippets only. The translated version changed between direct and workflow as page availability changed. Some article text and related links were still poorly selected. Cache hits mean direct and workflow times cannot estimate uncached production latency.
* With the independent human QA evidence, both language versions of the Grant example failed validation because the model attached a disproof to a nonnegative item. One retry was unsuccessful. In the vaccine case, replacing live retrieval with annotated evidence changed an incorrect contradiction into Insufficient Evidence. The satire example remained unresolved with human evidence. These mixed results suggest both retrieval and evidence reasoning need review. They cannot isolate one dominant cause. The reference arm passed no verdict or justification fields, filtered a verdict-like response and made no search requests. Reference evidence was drawn from the [original AVeriTeC distribution](https://huggingface.co/chenxwh/AVeriTeC/tree/main/data). Its source language is English.
* The deployment default remains V2 for continuity. V3-A is the simpler candidate for further development. Before another study, require explicit source spans for component judgments, review time and publisher context, separate headline and navigation text, and have bilingual reviewers annotate mismatches and natural Bangla examples. A larger preregistered development comparison should precede any decision on V3-B.

## Usage and validation

Estimated ceiling before the run was 100 Serper searches and 160 local inference attempts. Including the initial and revised runs, the ledger records 60 Serper attempts, 99 local model attempts and zero Cohere calls. Estimated additional API spend was USD 0 under the confirmed free plan. Account balance and billing were not independently verified. Local computing, storage and bandwidth are excluded. The full 7,068-row benchmark was not run. No subscriptions or upgrades were purchased.

See docs/contextual-v3.md for method, controls, limitations, label mapping and replay commands. Run python study_report.py from backend after development.py to validate paired inputs, scores and denominators and rebuild the ZIP. Checkpoint JSON files are local to the workspace. Do not send raw evidence to a third party without reviewing source permissions.
