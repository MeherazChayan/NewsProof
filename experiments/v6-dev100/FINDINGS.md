# V6 on the 102 development claims

34 Supported, 34 Contradicted, 34 Insufficient. Live search on 24 December 2026, claude-sonnet-5-6 at low effort. Fact-check sites, the
source article and dataset papers blocked. The target was a main score of 80% at 50% coverage. **The main score missed it.**

| | V5 Haiku | V6 Sonnet |
|---|---|---|
| Main score: right when it says Supported or Contradicted | 21/39 (54%) | **32/46 (70%), 95% interval 55 to 81%** |
| Coverage of Supported and Contradicted claims | 41% | **54%** |
| Overall accuracy | 41/102 (40%) | 54/102 (53%) |
| Macro F1 | 0.40 | 0.55 |
| Unable to Assess | 0 | 7 |

V5 and V6 differ in both design and model, so this is not a test of the design alone. On V5's saved pages, the V6
verdict step gave 17/31 with Haiku and 22/32 with Sonnet (steps2-3.csv).

Halves: a (rules chosen here) 16/22, b (confirmation) 16/24. No code changed between them.

**Secondary figures, not the target:**
- Weighted to the dataset's natural mix of labels: main score 82%, interval 70 to 92%. Conflict-labelled claims are excluded, so
  the real figure would be lower.
- On claims labelled Supported or Contradicted only: 32 of 37 verdicts right.
- Before the search for the opposite: 32/47. That step removed one wrong verdict and changed no correct one.

## The 14 wrong verdicts

- **9 are on claims labelled Not Enough Evidence**, 8 of them answered Contradicted. Several look settled by the cited pages:
  Nigeria's entire foreign debt was not paid off (debt of $27.7 billion in December 2019), and no coronavirus vaccine had been created in
  Israel by 12 March 2020. Two annotators should judge these without seeing the label or our answer.
- **2 read the claim too literally or by its exact date:** "former President Trump" while in office, and Okonjo-Iweala's
  appointment, labelled Supported although the final round was still open on the claim date.
- **3 are other errors:** a mob killing matched to different victims, South African load shedding with a brief exception, and
  US energy exports judged from annual figures.

27 of the 68 Supported or Contradicted claims ended as Insufficient and 4 as Unable to Assess. See "After the fixes".

## Leaks to know about

7 of the 46 verdicts used pages that check claims themselves but were not on the block list (syndicated Africa Check pieces, a
newspaper fact-check column, Fact Crescendo, News Literacy Project and others). Without those claims the main score is 27/39 (69%), so
they do not explain the result. Fact Crescendo and News Literacy Project are now blocked.

## Ceiling (ceiling.csv, steps2-3.csv)

With the annotators' own evidence, right when it decides and coverage:

| Model | V5 checks | V6 checks |
|---|---|---|
| Haiku | 22/27 (81%), 34% | 35/39 (90%), 53% |
| Sonnet | 21/23 (91%), 32% | 37/41 (90%), 54% |
| Opus | 26/29 (90%), 40% | 46/53 (87%), 69% |

These notes sometimes state the answer, so this is a best case. With no evidence: Haiku 34/66, Sonnet 54/88, Opus 60/95.

The 120 unseen claims have not been run.

## After the fixes

The 31 undecided Supported or Contradicted claims were reviewed. The largest cause is access: sites refused the reader 124
times (HTTP 403) across the 102 claims, and 46 other pages failed on size or had no readable paragraphs. In a sample of 110 search results,
24 answered 403.

Changed: tables and unmarked text are read, size limits are higher, failed pages no longer use up the page limit, refusing
sites are asked once, and the instructions no longer reject a claim over an out-of-date title or accept a similar case.

The instruction changes were rerun on the passages already saved for 93 claims, with Sonnet:

| | Before | After |
|---|---|---|
| Main score | 32/46 (70%) | 35/49 (71%) |
| Coverage | 60% | 63% |
| Correct | 54/93 | 56/93 |

Nine verdicts changed: five to correct, three to wrong, one from wrong to undecided but still not correct. This is within chance. With the annotators'
evidence nothing changed overall (67 correct before and after). The mob killing claim is still wrong. The page-reading changes
need new searches and have not been measured.

## Archive copies

Pages that refuse access or fail to load are now read from the Internet Archive when it has a copy. In a random sample of 110 search
results, 32 failed live, 25 of them with HTTP 403. The archive gave a readable copy of 13 of the 32, and of 11 of the 25. The effect on
verdicts has not been measured. Reading archived copies of refusing sites was approved on 24 December 2026 and replaces the
earlier rule of skipping them.

## Re-run with every fix

All 102 claims again, same settings, with the new claim splitting, page reading and archive copies. 666 Serper credits.

| | First V6 run | Re-run |
|---|---|---|
| **Main score** | 32/46 (70%) | **41/62 (66%), 95% interval 54 to 77%** |
| Coverage | 54% | **68%** |
| Overall accuracy | 54/102 (53%) | 57/102 (56%) |
| Unable to Assess | 7 | 2 |
| Decided claims labelled Supported or Contradicted | 32/37 right | 41/46 right (89%) |
| Decided claims labelled Not Enough Evidence | 9 | 16 |

**The target is not met.** Better evidence raised coverage by 14 points. The verdicts it added were right on claims with a Supported
or Contradicted label, but it also decided more claims labelled Not Enough Evidence, and each of those counts as wrong.

16 of the 21 wrong verdicts are on such claims. In several the cited page states the answer outright: the Harris campaign's
own release for its fundraising figures, and the South African budget speech for "35 500 existing jobs". Others rest on weaker
inferences, such as passenger phone use in Canada and voting machines in Texas. How many labels are wrong is a
judgement for people who have not seen our answers. It has not been made.

These claims have been studied closely, so this is a development result. A damaged PDF caused both failures and is fixed.
The 120 unseen claims have not been run.
