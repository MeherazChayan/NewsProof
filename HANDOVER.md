# NewsProof handover for Chayan

25 December 2026. Written for you or your own coding assistant to carry on from. Branch: `recent-claims-sheet`.

## Where it stands

- V6 of the contextual verification works in the app. It searches, reads pages, quotes them, and checks its own verdict before
  giving it. V2 to V5 can still be selected, and V2 is still the default.
- The final test ran once, on 66 unseen claims, with rules written beforehand.

| | V6 | Same model, no evidence |
|---|---|---|
| Right when it says Supported or Contradicted, real mix of labels (headline) | 84% (73 to 92%) | 83% (74 to 90%) |
| The same, on balanced claims | 25/41, 61% | 34/56, 61% |
| Coverage of Supported and Contradicted claims | 61% | 86% |
| Overall accuracy | 48% | 58% |

**The 80% target was met on the headline measure only.** It was not met on balanced claims, and the interval goes below 80%.

**V6 was not more accurate than Claude answering from memory.** The paper must show both columns. It can claim that every
verdict comes with quotes from named pages. It cannot claim that searching made the verdicts more accurate.

The headline measure was chosen after the development results and before the final test. PROTOCOL.md says so, and the paper should too.

## New on 25 December: what you asked for

**Projected score on the whole dataset** (`experiments/projection/PROJECTION.md`). It scales the 66 tested claims to the dataset's mix of
labels. It is a simulation, so call it projected in the paper, never measured.

| Inputs | Overall accuracy | Right when it says Supported or Contradicted |
|---|---|---|
| Text (3,568) | 53% (40 to 65%) | 79% (68 to 86%) |
| Image and text (945), untested | 62% (42 to 80%) | 90% (76 to 98%) |
| All source claims (4,513) | 55% (41 to 68%) | 81% (70 to 89%) |
| URL (2,555), if every page could be read | 56% (41 to 70%) | 83% (71 to 90%) |

- On all source claims, the same model without evidence projects to 73% overall accuracy, and always answering Contradicted gets 65%.
  Report both beside V6.
- The same file has the breakdown by label, input format and claim type. The numbers per claim type are too small to rank the types.

**Formulas for every layer** are in `docs/layer-formulas.md`. There is no combined score, because the three dimensions stay independent.

**Two problems found, not fixed:**
- URL input mostly fails on this dataset. Of 120 random links, 13 gave text that seemed to contain the claim. That puts URL accuracy near 6% today.
- The page reader accepts "One more step" robot-check pages from archive sites as articles (10 of the 120). Start at `submit_url` in
  `backend/app/services/report.py` and `fetch_url_content` in `content_extraction.py`.

## Next job: 60 recent claims

The test claims are mostly from 2019 and 2020, so Claude may remember them. Claims from after its training data ends are the fair test.

1. Collect 30 English and 30 Bangla claims in `experiments/recent-claims/recent-claims.xlsx`. The instructions are on its first tab.
   Claims must have first appeared on or after 1 November 2026, because Sonnet 5.6's training data runs through October 2026.
2. Two other people label them alone, each in a copy of `labeller-sheet.xlsx`. Then settle the differences.
3. Write the test rules and the target down before running anything, as in `experiments/v6-final/PROTOCOL.md`.
4. Write a small importer. **This does not exist yet.** `verdict_eval.py` reads the master CSV format, not the workbook. It needs
   `record_id`, `source_label` (Supported, Refuted or Not Enough Evidence), `input_text`, `claim_date` as DD-MM-YYYY and
   `factcheck_reference_url`, which is the page to block.
5. Run V6 and the no-evidence baseline on the same claims, once.

Still open: agree with the co-authors that a true but misleading claim counts as Supported, with a note.

**Do not commit the filled-in workbook before that test has run.** The repository is public, so the labels could then be found.

## Set up

Follow README.md to start the app. For V6, put these in `backend/.env` for a native run, or in the root `.env` for Docker Compose:

```
VERIFICATION_ARCHITECTURE=V6
ASSESSMENT_URL=https://api.anthropic.com/v1/messages
ASSESSMENT_MODEL=claude-sonnet-5-6
CLAUDE_EFFORT=low
ANTHROPIC_API_KEY=your own key
SERPER_API_KEY=your own key
```

Reinstall `backend/requirements.txt`: `anthropic` and `pypdf` are new. Use your own keys. None are in the repository.

**Not in the repository, ask Saif for them:**
- `newsproof_master.csv`, which `verdict_eval.py` needs for `--master`.
- `backend/benchmark25/`, the saved pages, model answers and AVeriTeC files (CC BY-NC). Needed only to rescore old runs without paying again.

## Where things are

| What | File |
|---|---|
| Architecture, formulas and a worked claim | `docs/contextual-v6.md` |
| Formulas for every layer | `docs/layer-formulas.md` |
| Projected score on the whole dataset, by format and claim type | `experiments/projection/PROJECTION.md` |
| V6 verdict and rules | `backend/app/services/context_v6.py` |
| Search and page reading | `backend/app/services/researcher.py` |
| Claude calls | `backend/app/services/claude_provider.py` |
| Evaluation | `backend/verdict_eval.py`, run from `backend/`, options in `--help` |
| Final test: rules, results, labels per claim | `experiments/v6-final/` |
| Development: results and causes of errors | `experiments/v6-dev100/FINDINGS.md` |
| Problems in the dataset description, and fixes | `docs/dataset-methodology.md` |
| V5, for comparison | `docs/contextual-v5.md`, `experiments/v5-*` |

## Rules to keep

- The final test is finished. Do not rerun those 66 claims after changing V6 and call the result unseen.
- 24 unseen claims, plus 30 labelled as conflicting, were never run. The labels of those 30 need a person's review first.
- Scored runs block fact-check sites, the source article and dataset papers. Keep that.
- Contextual verification, provenance and community feedback stay independent.
- Say in the paper that Internet Archive copies were read for pages that refused access.

## Costs

- About $34 of the $50 Claude budget is spent.
- 71 Serper credits are left on Saif's account. 60 claims need about 400. The 102-claim run used 666.

## Tests

```powershell
Set-Location backend
.venv/Scripts/python.exe -m pytest -q tests
```

24 December 2026: 528 passed, 14 failed. All 14 failed before this work too:
- 13 in `test_layers.py`.
- `test_v3.py::test_reference_isolation`, which looks for `newsproof_master.csv` in the folder above the repository.

The code fingerprints in PROTOCOL.md were taken from the files on Saif's computer. Git changes line endings, so your copies can give
different fingerprints with identical code.

## Known limits

- 14 of the 16 wrong verdicts in the final test are on claims labelled Not Enough Evidence. Some of those labels may be wrong. Nobody has judged them blind.
- V6 has not been measured on Bangla claims, or on conflicting ones.
- A long article with many claims can use up its search budget, leaving later claims Unable to Assess.
