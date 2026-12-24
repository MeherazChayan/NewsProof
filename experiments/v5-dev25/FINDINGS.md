# V5 findings on the 25 development claims

Same 25 claims and identical saved evidence for every arm. V4 results are the saved run. V5 used
command-a-03-2025. **These are development figures. V5 was revised after seeing them.** The held-out
evaluation has not been run, so nothing here supports the 80% target.

| Arm | Correct | 95% interval | Supported or Contradicted verdicts, correct / given | Failures | Verdict calls |
|---|---|---|---|---|---|
| V4 | 8/25 (32%) | 17-52% | 7/7 | 1 | 50 |
| V5, first version | 16/25 (64%) | 45-80% | 16/20 | 0 | 36 |
| **V5, revised (current)** | **15/25 (60%)** | 41-77% | **15/17** | 0 | 38 |
| V5 without the second call | 16/25 (64%) | 45-80% | 16/19 | 0 | n/a |
| V5 model verdict, citations ignored | 17/25 (68%) | 48-83% | 17/21 | 0 | n/a |
| Always "Contradicted" | 16/25 (64%) | 45-80% | 16/25 | 0 | 0 |

V5 does not beat always answering "Contradicted" on this sample, because 16 of 25 claims have that
label. Macro F1 is 0.45 for V5 and 0.29 for V4. On the 19 claims whose passages do not read like a
fact check, V5 has 11 correct and V4 has 5. The first version has one more correct answer but twice as
many wrong decisive verdicts, so the revised version was kept.

## Claude models on the same evidence

V5 changed once more here: an inference now counts if the blind second call confirms it. Cohere was rerun
under the same rule and its results did not change. Costs include every call and slightly overstate a single run.

| Model and effort | Correct | Wrong decisive verdicts | Macro F1 | Cost per 100 claims |
|---|---|---|---|---|
| Cohere command-a | 15/25 | 2 | 0.45 | trial quota |
| Haiku 5.5 medium | 14/25 | 1 | 0.41 | $0.08 |
| Haiku 5.5 high | 8/25 | 0 | 0.29 | $0.11 |
| Sonnet 5.6 low | 12/25 | 0 | 0.42 | $1.13 |
| Sonnet 5.6 medium | 10/25 | 0 | 0.38 | $1.19 |
| Opus 5.6 low | 11/25 | 0 | 0.40 | $1.82 |
| Opus 5.6 medium | 11/25 | 0 | 0.40 | $2.08 |

- Provisional choice: Haiku 5.5 at medium effort for cost. Sonnet 5.6 at low effort where a wrong verdict is
  worse than no verdict. Gaps of a few claims can be chance on 25 claims, and each setting ran once.
- More effort or a larger model did not help. They abstained more, often for sound reasons. On claim 8, Opus
  noted that the passages discuss legal power to mandate vaccines, not any plan.
- No model got claims 2, 5, 9, 12, 15, 16, 22, 23 or 24. The best possible model choice reaches 16/25 on this
  evidence, so better page reading and search matter more than the model.
- These public claims may be in any model's training data. A run without evidence is still needed.

## Why V4 missed nine claims the direct model got right

"Justified" is one reading of the saved passages by the developer's assistant. A person should confirm it.

| # | Lost at | Do the passages justify the expected verdict? | V5 |
|---|---|---|---|
| 6 | Rating: reason says "directly contradicts", direction is 0 | Yes | Correct |
| 21 | Rating: reason denies the claim, direction is 0 | Yes | Correct |
| 25 | Rating: reason says "directly contradicts", direction is 0 | Yes | Correct |
| 16 | Decision rule: only a search snippet says the tweet is fake | Yes, but snippet only | Insufficient |
| 22 | Decomposition drops "after", so "personal reasons" refutes nothing | Partly | Insufficient |
| 1 | Rating | No. The waves cited are in Canada in 2021 | Correct label, weak evidence |
| 12 | Numeric check | No. "Nearly 1 in 2" does not state 52% | Insufficient |
| 15 | Rating | No. The passages cover other shootings | Insufficient |
| 24 | Component coverage | No. 11.6 million appears nowhere | Insufficient |

So the main loss is the rating call. It writes the right reason and then encodes the wrong number.
The 84% direct result is not a safe target either. At least four of those verdicts lacked evidence.

## Changed verdicts, V4 to V5

- Fixed: 1, 3, 4, 6, 18, 19, 21, 25. Claims 3 and 4 were lost to spacing in quotes. Claim 19 rests on
  "guidelines are optional", which is indirect.
- New error: 9. V5 cites AARP's spending on TV ads, with no check that it concerns the same campaign.
- New error: 17. V5 refutes a 40% oil price drop with a 30% drop at another time.
- Recovered from failure: 2 is now Insufficient Evidence, not a technical failure. It still counts as wrong.

The second call lost one correct verdict (22) and removed one wrong one (12). It is worth keeping only if
the held-out run confirms it reduces wrong decisive verdicts.

## What still limits accuracy

On the original evidence, claims 2, 12, 15, 23 and 24 have no passage that settles them, so no verdict rule can fix them
honestly. Claim 23 repeats 12.

## New page reader

Both readers ran on the same day with the same saved searches and claim plans, and with fact-check pages blocked.
The original evidence included some fact-check pages, so scores here are lower than in the tables above.

| | Old reader | New reader |
|---|---|---|
| Pages read | 95 | 163 |
| Stuck claims with settling evidence, of 9 | 0 | 3, plus 1 partly |
| Haiku 5.5 medium, correct | 11/25 | 11/25 |
| Haiku wrong decisive verdicts | 1 | 1 |
| Cohere, correct | 14/25 | 14/25 |
| Cohere wrong decisive verdicts | 1 | 2 |

**The new reader finds better evidence but did not raise accuracy.** It meets the keep rule set before the run
(more settling evidence, wrong decisive verdicts no higher than Haiku 1 and Cohere 2), so it stays. Evidence was judged before
the verdicts were run, in evidence-judgement.csv. Per-claim verdicts are in reader-comparison.csv.

- Haiku gained 2, 6 and 13. It lost 15, 18 and 25.
- Cohere gained 6 and 18. It lost 17 and 21.
- 16 is a new wrong Supported verdict for both. A news site reported a fake tweet as genuine, and the page exposing it
  was not among the passages. More pages also bring in more unreliable ones.
- 15 now has the right evidence. Cohere uses it. Haiku's second check says it does not name the shooter's politics.
- 17 and 9 mix figures from different periods, which date handling should address.
- 21 was lost because the deciding quote is the page title, and titles are not accepted as quotes.

Between readers, Haiku changed on 9 of 25 claims for no net gain. The old reader opened 67 of the 101 pages it first read. The rest
failed, were blocked as fact checks or were not reached. This sample is too small and too familiar to steer more
changes. Use a larger development set next.

## Held-out evaluation, ready but not run

../v5-heldout/split.csv holds 120 claims, 30 per label. It excludes 571 sources, including these 25.
The code is still changing, so the configuration is not frozen yet. Development has moved to ../v5-dev100/FINDINGS.md.
