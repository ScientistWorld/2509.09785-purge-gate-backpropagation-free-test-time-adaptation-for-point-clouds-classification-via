# Overview

Purge-Gate (ICCV 2025) is a backpropagation-free test-time adaptation method for point-cloud
transformers: before the first attention layer it removes the tokens that look most shifted from the
source domain, tries a few purge sizes and keeps, per sample, the prediction with the lowest entropy.

This gym evaluates test-time adaptation on the paper's ModelNet40-C benchmark (15 corruptions at
severity 5, plus clean inputs) with a frozen Point-MAE classifier, the architecture the paper adapts.
The hidden test runs each method itself on an unlabeled, episodic stream of target batches.

Reference results on the hidden split (top-1 %, family means; 15-corruption mean in the last column):

| | noise | density | transform | clean | 15-corruption mean |
|---|---|---|---|---|---|
| source_only (no adaptation) | 55.54 | 67.23 | 71.36 | 91.25 | 64.71 |
| bn_reset_only | 66.22 | 71.23 | 75.15 | 90.44 | 70.87 |
| PG-SP (reference) | 70.76 | 69.48 | 72.54 | 87.76 | 70.93 |
| PG-SF | 68.10 | 68.98 | 73.44 | 88.74 | 70.17 |

See `HARDENING.md` for how the test was checked and `briefing/evaluation.md` for the protocol.
