# Final test of V6 on unseen claims

Run once on 24 December 2026 by the rules in PROTOCOL.md. The code fingerprints matched after the run. The run stopped at the
search-credit limit after 66 of 90 claims (22 per label), and all 66 are scored. 41 of them got a Supported or Contradicted verdict.

| | V6 | Same model, no evidence |
|---|---|---|
| **Headline: right when it decides, natural mix** | **84% (73 to 92%)** | **83% (74 to 90%)** |
| Right when it decides, balanced claims | 25/41, 61% (46 to 74%) | 34/56, 61% (48 to 72%) |
| Coverage of Supported and Contradicted claims | 61% | 86% |
| Overall accuracy | 32/66, 48% (37 to 60%) | 38/66, 58% (46 to 69%) |
| Macro F1 | 0.49 | 0.54 |
| Decided claims labelled Supported or Contradicted | 25/27 right | 34/38 right |
| Failures | 0 | 0 |

## What can be claimed

- V6 met the target written before the test: at least 80% on the natural-mix headline, with at least 50% coverage. The interval
  reaches down to 73%, so a true value below 80% is not ruled out.
- **V6 was not more accurate than the same model answering from memory.** These are public claims, mostly from 2019 and 2020,
  that the model may have met in training. This test cannot separate checking evidence from remembering.
- What V6 adds is an answer that can be checked: quotes located in named pages, and no verdict without them.
- On the balanced claims V6 did not reach 80%.
- 14 of the 16 wrong verdicts are on claims labelled Not Enough Evidence. Labels were used as published.
- Conflict-labelled claims were not tested. Natural-mix weights leave them out.

## What would settle it

New claims, published after the model's training data ends, with labels from people. There the no-evidence baseline cannot rely on memory.

Per-claim results are in results.csv.
