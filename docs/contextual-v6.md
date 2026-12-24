# Contextual verification V6

Set VERIFICATION_ARCHITECTURE=V6 in backend/.env and restart the API. V6 searches for itself only with Claude
(ASSESSMENT_URL=https://api.anthropic.com/v1/messages, measured with ASSESSMENT_MODEL=claude-sonnet-5-6 and
CLAUDE_EFFORT=low). With another provider it uses the V5 page reader and the V6 verdict step. V2 to V5 are still selectable.
Provenance and community feedback are not touched, so the three research dimensions stay independent.

## Architecture

```mermaid
flowchart TD
  A[Claim and claim date] --> B[1 Split into at most 3 parts<br/>Claude]
  B --> C[2 Research loop<br/>Claude chooses, code searches and reads<br/>8 searches, 12 pages]
  C --> D[3 Verdict and findings with quotes<br/>Claude]
  D --> E[4 Locate every quote<br/>code]
  E --> F[5 Blind second check of parts and whole claim<br/>Claude]
  F --> G[6 Decision rule<br/>code]
  G -->|Supported or Contradicted| H[7 Search for the opposite<br/>2 searches, 3 pages]
  H -->|new passages| D
  H -->|nothing new| I[Final verdict]
  G -->|Insufficient or Conflicting| I
```

| Stage | In | Out | Code |
|---|---|---|---|
| 1 Split | Claim | Parts, stated by the claim itself | `Session.model`, `PLAN_TASK` |
| 2 Research | Claim, date, parts | Up to 12 page passages. Claude picks passage numbers, so it cannot alter the text | `researcher.investigate` |
| 3 Verdict | Parts, passages | Findings (part, direction, basis, quotes) and a verdict | `Session.assess` |
| 4 Locate | Findings | Findings whose quotes exist, with offsets | `ground`, `grounding.locate` |
| 5 Second check | Claim, date, statements, extracts. Not the proposed directions or verdict | A judgement for each part and for the whole claim | `Session.second` |
| 6 Decide | All of the above | S_plus, S_minus and the verdict | `rules`, `Session.assess` |
| 7 Opposite search | Claim and provisional verdict | New passages, then stages 3 to 6 again | `Session.compare` |

Stage 2 reads paragraphs, data tables and pages without paragraph markup, HTML up to 6 MB and PDFs up to 25 MB. A page that fails to
load does not use up the 12, but there are at most 24 tries. A site that refuses access is not asked again for that claim.
If a page refuses access or does not load, the Internet Archive copy closest to the claim date is read instead, at most one
archive request a second. The archive address is what the report cites. Set V6_ARCHIVE=false to turn this off.

Stages 3 and 5 judge the point the claim makes: an out-of-date title does not make it false, and something reported within a
few days of the claim date counts as true at that date. A similar case elsewhere is not evidence about a particular event.

A provider failure, a spent quota, or no page loading at all gives Unable to Assess, never Insufficient Evidence.

## Formulas

**Claim.** Claim *x* made at time *t* has parts P = {1, ..., n}, n <= 3.

**Paragraph score** (`researcher.best`). For paragraph *p* among N on a page, and wanted words W and figures V:

    score(p) = sum over w in W and p of ln(1 + N / df(w)) + 2 * |V and figures(p)|

df(w) is the number of paragraphs containing w. The 10 best are shown and at most 4 per page are kept.

**Late page** (`late`). late(s) = 1 if published(s) > t + 30 days. Late pages are marked for the model, not removed.

**Finding.** f = (c, d, b, Q): part c, direction d in {-1, 0, 1}, basis b, quotes Q. Q* is the subset of Q found word for word
in its passage.

**Admission** (`ground`):

    admit(f) = [d != 0] and [b != silence] and [Q* not empty] and not (b = fabricated and d = 1)

**Able to settle** (`settles`). Search excerpts, rumor and unreliable pages never settle a part:

    settle(f) = admit(f) and [b in {stated, combined, fabricated}] and [some quote in Q* is from an opened page]

fabricated means a passage says outright that the story began as satire, a hoax or an invention.

**Second check.** r(f) in {-1, 0, 1} is the blind judgement of the part, w in {-1, 0, 1} that of the whole claim.

    confirm(f) = settle(f) and [r(f) = d(f)]
    H = {c : some confirmed f has d = 1}      parts shown true
    X = {c : some confirmed f has d = -1}     parts shown false

**Decision** (`rules`, option "both"). m is the first model's verdict as a sign: 1 Supported, -1 Contradicted, otherwise 0.
K = 1 if two confirmed findings oppose each other on one part, from different pages with different text.

    Conflicting Evidence   if K = 1
    Contradicted           if X is not empty and m = w = -1
    Supported              if X is empty and H = P and m = w = 1
    Insufficient Evidence  otherwise

**Levels shown in the report:**

    S_plus  = 2 if Supported or Conflicting, else 1 if an unrejected finding has d = 1, else 0
    S_minus = 2 if Contradicted or Conflicting, else 1 if an unrejected finding has d = -1, else 0

`decision.label` maps (2,2) to Conflicting, (2,<2) to Supported, (<2,2) to Contradicted, and the rest to Insufficient.

**Opposite search** (`Session.compare`). Let v1 be a Supported or Contradicted verdict and v2 the verdict after adding opposing
passages. The result is Insufficient if v1 and v2 are opposite, otherwise v2. With no new passages it is v1.

**Evaluation** (`verdict_eval.measure`, `wilson`). y is the label, v the verdict, D = {Supported, Contradicted}:

    main score = |v in D and v = y| / |v in D|
    coverage   = |y in D and v in D| / |y in D|
    macro F1   = mean over labels k of 2 TP_k / (actual_k + predicted_k)
    natural-mix main score = sum_k pi_k P(v = k | y = k), k in D, divided by sum_k pi_k P(v in D | y = k)

pi_k is the label's share of the dataset's text claims (971 Supported, 2,047 Contradicted, 317 Insufficient). Conflict-labelled
claims are left out. A failure counts as wrong in accuracy. For k correct of n, p = k/n and z = 1.96, the interval is Wilson's:

    (p + z^2/2n +- z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n)

The natural-mix interval is a bootstrap within labels, 4,000 draws.

## Worked claim

"20% of African Americans had jobs where they could work from home during the Covid 2020 crisis"

1. One part: "Approximately 20% of African Americans had jobs that allowed them to work from home during the COVID-19 crisis in 2020."
2. An Economic Policy Institute page is read.
3. Finding f = (1, 1, stated, {"Only 16.2% of Hispanic workers and 19.7% of black workers can telework"}), verdict Supported.
4. The quote is in the page, so admit(f) = settle(f) = 1.
5. The blind check gives r(f) = 1 and w = 1. So H = P, X is empty and m = w = 1.
6. S_plus = 2, S_minus = 0: Supported. V5 answered Insufficient Evidence.

## What changed

| | V4 | V5 | V6 |
|---|---|---|---|
| Search | Fixed queries | Fixed queries, better page reader | Claude searches, reads and searches again, with date limits |
| Parts | No limit | No limit | At most 3, only what the claim states |
| Quote rule | One quote per part | One quote per part | Several quotes can settle a part together |
| Second check | Every passage rated again | Only flagged quotes | Every settling finding, and the whole claim |
| Missing number in a quote | Rejected | Rejected | Flagged. The second check decides |
| Story traced to satire or a hoax | Insufficient | Insufficient | Contradicted |
| Claim date | Not used | Off by default | Used. The app takes today |
| Search for the opposite | One fixed query | One fixed query | Before every Supported or Contradicted verdict |

Measured effect of each change, on the 102 development claims, is in experiments/v6-dev100/FINDINGS.md. V4 was only run on the
earlier 25 claims.

Final test on 66 unseen claims (experiments/v6-final/RESULTS.md): right in 84% of its Supported and Contradicted verdicts at the
natural mix of labels (73 to 92%), 61% on balanced claims, 61% coverage. The same model without evidence scored 83%, 61% and 86%.

**Tried and dropped:** dropping late pages (V5 test, removed useful evidence without replacement); deciding from parts alone
or from the whole claim alone (nearly equal, the stricter rule was fixed on half the claims); Haiku and Opus as researcher.

## Limits

- Claude may remember these public claims. In the final test V6 was not more accurate than the same model without evidence.
- About one search result in five refuses automated readers. In a sample, the archive had a readable copy of 11 of 25 such pages.
  The paper should state that archived copies of refusing sites were read.
- Date-limited Google results often hide the address. It is then found with a second search on the same site (one more credit).
- Model and search budgets are per submission, so a long article with many claims can leave later claims Unable to Assess.
