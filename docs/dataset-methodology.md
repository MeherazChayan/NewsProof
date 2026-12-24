# Dataset review for the technical evaluation

Counts below were recomputed from newsproof_master.csv. Every count in the dataset description
matches: 7,068 inputs, 4,513 source claims, 2,555 URL rows, 2,080 distinct URLs, 1,392 images.

## Problems to fix before reporting results

1. **The unit of analysis is the source claim, not the input.** Report n = 4,513 claims with 7,068
   derived inputs. Never pool the formats into one accuracy figure. Compute intervals per source claim.
2. **AVeriTeC repeats claims.** 67 groups of identical claims cover 193 records. 8 groups span train and
   development, and 19 groups carry different labels for the same wording. Keep each group in one split,
   and exclude or adjudicate the 19. Another 350 fact-check articles each cover several claims (1,572 in
   all), so group by article as well.
3. **Conflicting Evidence/Cherrypicking is two things.** The AVeriTeC paper defines it as covering "both
   conflicting evidence, and technically true claims that mislead by excluding important context". All
   233 text claims need adjudication before NewsProof's Conflicting Evidence can be scored. Use two
   annotators, written criteria and an agreement figure. Report this class separately until then.
4. **URL labels belong to a claim, not a page.** 174 URLs carry several claims and 99 of them have mixed
   labels. More than half of the rows point to social media (1,338 of 2,555) and many to archives. Score
   URL input only where the page loads and contains the claim. Report the rest as unavailable.
5. **The image subset cannot support an accuracy claim.** 897 of 945 are Refuted, so always answering
   "Refuted" scores 94.9%. Only 17 are Supported. Use macro F1 and per-class recall, or a balanced
   subset, and call it a case study of the image pathway.
6. **Leakage has three routes.** Live search can return the source fact check. It can return pages written
   after the claim. The model may have seen these public datasets in training. Block fact-check sites and
   the source article, report results with and without flagged passages, restrict evidence to before the
   claim date where a date exists (105 claims have none), and add a no-evidence model baseline.
7. **The claims are old.** Dated AVeriTeC claims are mostly from 2019 and 2020. Pages have changed or gone,
   and words like "current" now mean something else. Give the system the claim date and report the date
   of retrieval.
8. **There is no natural Bangla.** The CSV has no Bangla rows. The 41 Bangla inputs were translations, so
   they test translation robustness only. A bilingual claim needs independently collected Bangla claims
   with two bilingual annotators, for example from Bangladeshi fact-checkers, with permission.
9. **The three-class mapping hides errors.** It merges missing evidence with conflicting evidence. Make the
   four-class result primary and the three-class result secondary.
10. **Labels have a noise ceiling.** Agreement on re-annotated claims was kappa 0.619 for AVeriTeC and
    0.742 for AVerImaTeC. Discuss the 80% target against this.

## Recommended design

- Development: every source used so far. Final test: unseen sources, frozen once, run once.
- Primary measure: four-class macro F1 on text. Also give accuracy over all eligible attempts with a 95%
  interval, wrong decisive verdicts, coverage and technical failures.
- Baselines on the same claims: majority class, model without evidence, model with evidence, and V4.
- Balanced sampling gives usable per-class figures. Also report accuracy weighted to the natural class mix.
- Citation correctness judged by two people on a sample, without seeing the dataset label.
- About 246 claims are needed for a 95% interval of plus or minus 5 points at 80% accuracy.

## Wording for the paper

- Say "an evaluation collection derived from two existing datasets", not "a dataset we constructed".
- Both source datasets are published under CC BY-NC 4.0. Check image rights before sharing images.
- State that 410 text records were examined during development and that the full set was not evaluated.
- TRUE, audio and video belong in future work. Do not list them as part of the collection.
- Labels validate factual verdicts only, not provenance, image authenticity or community feedback.

Draft: "We assembled an evaluation collection from the publicly labelled training and development splits
of AVeriTeC (3,568 claims) and AVerImaTeC (945 image-text claims). From these 4,513 source claims we
derived 7,068 system inputs in three formats: text, image with text, and URL. Inputs derived from the
same claim share a source identifier, are kept in the same split, and are not treated as independent
observations. We excluded the official test splits because their labels were not available to us."

## Citations

- Schlichtkrull, M., Guo, Z., Vlachos, A. AVeriTeC: A Dataset for Real-world Claim Verification with
  Evidence from the Web. NeurIPS 2023 Datasets and Benchmarks Track. arXiv:2305.13117
- Cao, R., Ding, Z., Guo, Z., Schlichtkrull, M., Vlachos, A. AVerImaTeC: A Dataset for Automatic
  Verification of Image-Text Claims with Evidence from the Web. NeurIPS 2025 Datasets and Benchmarks
  Track. arXiv:2505.17978
- Niu, K., Xu, D., Yang, B., Liu, W., Wang, Z. Pioneering Explainable Video Fact-Checking with a New
  Dataset and Multi-role Multimodal Model Approach. AAAI 2025, 39(27), 28276-28283. Future work only.
