# Final test of V6: rules written before the run

Written on 24 December 2026, before any of these claims was run or read.

**System.** V6 exactly as fingerprinted below. claude-sonnet-5-6 at low effort for research, verdict and checks. Claims are split by
claude-haiku-5-5, as in development. 8 searches, 12 pages, archive copies on. Fact-check sites, the source article and dataset
papers blocked.

**Claims.** The 120 unseen claims frozen in experiments/v5-heldout, without the 30 conflict-labelled ones, whose labels no person has
reviewed. The other 90 run in the order of order.csv: one Supported, one Contradicted, one Not Enough Evidence, and repeat. Each
claim runs once. A failure stays a failure.

**Stopping.** The run stops before a group of 6 claims if fewer than 110 Serper credits are left, to keep 50. Results play no part in
this. Claims after the last complete group of three are not scored.

**Headline.** Main score weighted to the dataset's natural mix (971 Supported, 2,047 Contradicted, 317 Insufficient): of
the Supported and Contradicted verdicts given, the share that match the label. 95% interval by bootstrap within labels, 4,000 draws.

**Always shown beside it.** The unweighted main score on the balanced claims with a Wilson interval, coverage, overall
accuracy, macro F1 and failures.

**Baseline.** The same model on the same claims with no evidence.

**Disclosure.** The balanced main score was the target during development. It stayed at 66 to 70%, mostly because of claims labelled
Not Enough Evidence. The natural-mix headline was chosen after seeing development results (82 and 84%), and before this test.
The target is 80% with coverage of at least 50%. Labels are used as published. No code or rule changes after this point.

    sha256
    f691702afde681ba3d444d44db8ba8ec315f386d497bbf7b4881917d6c2f0448  backend/app/services/context_v3.py
    641bf1bda86d68aaef46a104b27e7a673bc17f8aa72238e3bc13e32bbc07333e  backend/app/services/context_v4.py
    f907bf43ebdb7cb56906d87623e81b7305f2a143c72c6dfdc14ac823bb750584  backend/app/services/context_v5.py
    e168fadacd91d9845d731c98b0929b8c171cdcc781795695699ea2bb4136ca67  backend/app/services/context_v6.py
    afb38462d13ea0db04acdd676aa840510ae16a5c5c0c1596f94245a457d8daf2  backend/app/services/researcher.py
    f8f42277d8bc093ab7461a00c7f07003fd4ac364f5b6f05f6a827089d3cd319e  backend/app/services/grounding.py
    cea06788c15644954621e5f96342d58151fa008dac168c1b1944c78367cabc89  backend/app/services/claude_provider.py
    39ab3765a083738e553c8f460b214d0f40f491bd3d1baf0c1f064a9cd6cbb79b  backend/app/services/contextual.py
    759b3c87fdf904b96512d6e87787867effc43648668a255d8d63acc6ebea3369  backend/app/services/retrieval_v3.py
    5f9366265ff68a280c09f0129a2944e1bd566b43c708e00b313f0381966301a4  backend/app/services/retrieval_v5.py
    d1c2c30df8b000b58cdb9d122635eee31a792ace6a86b1bd55f152cc7b23aaed  backend/app/services/search_providers.py
    4fd32ebfd8bba34ec8d90057c78f814bb076c27e912ccab6388cb1b811a08a01  backend/app/services/decision.py
    7ad206a9e5bf6da5232c0783ce4858181022b08152424f56ec55a409336abb1d  backend/app/services/collective.py
    9d91d6585053fd0d3361034b7100bcbe6715ddf8b3f2129573eee5095b9268e9  backend/app/config.py
    ec23fc24533d0e92451dc58f18a7b9260cbf66aa3f41529e44a1fb90a472003f  backend/verdict_eval.py
