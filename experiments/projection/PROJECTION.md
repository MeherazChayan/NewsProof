# Projected score on the whole dataset

25 December 2026. **This is a simulation, not a test.** V6 was run on 66 unseen text claims. Those results are scaled to all 7,068 inputs
using the dataset's own mix of labels. No new claim was run. In the paper, call these figures projected, never measured.

## Likely result

95% ranges in brackets.

| Inputs | Number | Overall accuracy | Right when it says Supported or Contradicted | Always answering Contradicted |
|---|---|---|---|---|
| Text | 3,568 | **53% (40 to 65%)** | **79% (68 to 86%)** | 57% |
| Image and text | 945 | 62% (42 to 80%), untested | 90% (76 to 98%), untested | 95% |
| **All source claims** (text, image and text) | **4,513** | **55% (41 to 68%)** | **81% (70 to 89%)** | 65% |
| URL, if every page could be read | 2,555 | 56% (41 to 70%) | 83% (71 to 90%) | 69% |
| URL, with the pages that can be read today | 2,555 | about 6% (3 to 10%) | 83% (69 to 92%) | 69% |

All 7,068 inputs together come to about 37% as things stand, or 55% if every URL page could be read. Do not use either as the headline: the
URL rows repeat source claims already counted, so the inputs are not independent.

**The same model without evidence is projected higher on overall accuracy,** 73% (62 to 82%) on all source claims, and level on right when it
decides, 81% (72 to 87%). V6 is more cautious: it decides 65% of the Supported and Contradicted claims, against 89%. The model may remember these
public claims, so this does not show how either would do on new ones.

### Why 79% here and 84% in the final test

The final test's 84% leaves out the 233 text claims labelled as conflicting or cherry-picked. V6 was never run on them. Here they count as wrong
every time. Leaving them out gives 84% again for text, and 86% for all source claims.

## By label (measured, final test)

| Correct label | Right | V6 also said |
|---|---|---|
| Supported | 11/22 (50%) | Insufficient 10, Contradicted 1 |
| Contradicted | 14/22 (64%) | Insufficient 7, Supported 1 |
| Not Enough Evidence | 7/22 (32%) | Contradicted 11, Supported 3, Conflicting 1 |
| Conflicting or cherry-picked | Not tested | |

## By input format

- **Text.** The only format V6 was tested on.
- **Image and text.** V6 reads the caption and any words in the image. It does not look at the picture. The row assumes these claims are as
  easy as text ones, which is probably too generous. 897 of the 945 are labelled Refuted, so accuracy here means little.
- **URL.** On 25 December 2026 the app's page reader was tried on 120 random dataset links (url-sample.csv):
  - 40 gave something it accepted as text.
  - 10 of those 40 were "One more step" robot checks from archive sites, wrongly accepted as articles.
  - In 13 of 120 (11%, 95% interval 6 to 18%) the text contained at least 60% of the claim's longer words and numbers. This is an automatic
    check, not a person's judgement.
  - Most links are social media posts or archived copies. A failed page gives no verdict. It is not a wrong verdict, but counts as not right here.

## By type of claim (text)

AVeriTeC's own claim types. A claim can have more than one, so rows overlap.

| Type | Claims | Projected accuracy | Projected right when it decides | Right in final test | Right in development |
|---|---|---|---|---|---|
| Event or property | 2,079 | 54% (40 to 67%) | 81% (69 to 88%) | 23/41 | 32/57 |
| Numerical | 1,154 | 49% (37 to 61%) | 73% (63 to 82%) | 4/17 | 18/36 |
| Causal | 407 | 54% (39 to 68%) | 79% (67 to 88%) | 6/9 | 6/10 |
| Quote | 364 | 57% (40 to 73%) | 83% (69 to 91%) | 2/7 | 7/11 |
| Position statement | 267 | 53% (38 to 66%) | 78% (65 to 87%) | 4/5 | 4/4 |

- **The projected columns differ only because each type has a different mix of labels.** They do not say V6 is better at one type.
- The last two columns are what was measured, on sets with equal numbers of each label. They are too small to rank the types.
- Numerical claims are the one to look at: 4 of 17 in the final test, although 18 of 36 in development.

## Method

For label $`y`$, let $`a_y`$ be the share of tested claims given the right verdict, $`q_y`$ the share given Supported or Contradicted, and $`n_y`$
the number of claims in the dataset. $`g`$ is the share of pages that can be used, 1 except for URLs. $`D`$ is {Supported, Contradicted}.

```math
\text{accuracy} = \frac{g \sum_y n_y a_y}{\sum_y n_y}
\qquad
\text{right when it decides} = \frac{\sum_{y \in D} n_y a_y}{\sum_y n_y q_y}
```

For text: (971 × 0.500 + 2,047 × 0.636 + 317 × 0.318 + 233 × 0) / 3,568 = 0.529.

Ranges come from 4,000 simulations (seed 2026). Each one resamples the tested claims within their labels, resamples the page test for URLs, and
then draws a result for every claim in the dataset.

## Assumptions

1. The unseen claims behave like the 66 tested ones with the same label. These had been filtered to avoid shared articles and duplicates.
2. Conflict-labelled claims are always wrong, and decided as often as the average label. V6 can answer Conflicting, so this is cautious.
3. Dataset labels are right. Some Not Enough Evidence labels may not be.
4. Image and URL claims are as hard as text claims once the text is available.

The ranges cover chance in the samples only, not a failure of these assumptions. As a cross-check, the 102 development claims give nearly the
same answer for all source claims: 55% (44 to 67%) and 80% (70 to 88%). There are no Bangla rows in the dataset, so this says nothing about Bangla.

## Files

- projection.csv: every figure, including the no-evidence baseline and development results.
- measured-by-type.csv: measured results for each claim type.
- url-sample.csv: the 120 links tried.
- project.py: the calculation. It needs the master CSV, and the AVeriTeC files for claim types.
