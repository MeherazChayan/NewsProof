# V5 on 102 development claims

34 Supported, 34 Contradicted and 34 Insufficient claims that earlier samples had already used. No overlap with the 120
unseen claims. V5 page reader, fact-check sites and source articles blocked, claim plans by Haiku 5.5. Conflict labels are
left out until reviewed. Always giving one answer scores 34/102 (33%).

| Setting | Correct | 95% interval | Supported or Contradicted verdicts, correct / given | Macro F1 | Accuracy at the dataset's class mix |
|---|---|---|---|---|---|
| Haiku 5.5 medium | 40/102 (39%) | 30-49% | 21/40 | 0.39 | 37% |
| Cohere command-a | 41/102 (40%) | 31-50% | 24/48 | 0.40 | 41% |
| Haiku, dataset papers removed | 41/102 (40%) | 31-50% | 21/39 | 0.40 | 37% |
| Haiku, dataset papers removed, claim dates | 43/102 (42%) | 33-52% | 17/30 | 0.39 | 32% |

**This is far below 80%.** The 25-claim scores (44 to 64%) were too favourable. 16 of those 25 claims were Contradicted.

## Date handling

The model is told the claim date, and pages published more than 30 days later are dropped. Compared with the third row:

- Wrong Supported, Contradicted or Conflicting verdicts fell from 18 to 13.
- Correct Supported or Contradicted verdicts also fell, from 21 to 17. The gain in correct answers (+2) is within chance
  and comes from answering Insufficient more often.
- It removed 148 passages from 79 claims and nothing replaced them. Some later pages were useful, such as a biography.
- Not proven. It is off unless a plan has claim_date, which the app does not set.

The fair next test is to search for pages from the right period, so that usable evidence replaces what is dropped.

## Other error sources (one reading of the logs, to be confirmed by a person)

- **Missing evidence is the largest group.** 22 of 34 Supported claims and 18 of 34 Contradicted claims end as Insufficient
  with Haiku.
- **Period mismatch:** about 12 of the 35 claims wrongly decided by either model.
- **Invented claim parts:** Haiku adds parts such as "the assertion attributes the claim to..." that must then be proven. It
  wrote one plan in French. 28 of 102 claims were split into four or more parts.
- **Unreliable pages:** satire (The Onion) and a campaign's own release were taken as fact by Cohere.
- **Debatable labels:** some Insufficient labels reflect what annotators found. "Hot lemon can cure all cancers" is labelled
  Not Enough Evidence, and both models answered Contradicted from a National Academies page.
- **Leak found:** two arXiv papers that discuss these dataset claims were used as evidence. Paper hosts are now blocked in
  evaluation.
- A spent Cohere ranking quota used to stop the verdict model as well. Fixed in V5.
