# Overview

Purge-Gate (ICCV 2025) is a backpropagation-free test-time adaptation method for point-cloud
transformers: before the first attention layer it removes the tokens that look most shifted from the
source domain, tries a few purge sizes and keeps, per sample, the prediction with the lowest entropy.

This gym evaluates test-time adaptation on the paper's ModelNet40-C benchmark (15 corruptions at
severity 5, plus clean inputs) with a frozen Point-MAE classifier, the architecture the paper adapts.
The hidden test runs each method itself on an unlabeled, episodic stream of target batches.

Reference results on the hidden split (top-1 %; `modelnet40c` = mean / worst of the 15 corruptions,
family means for reading only):

| | modelnet40c mean | worst | noise | density | transform | clean |
|---|---|---|---|---|---|---|
| source_only (no adaptation) | 64.98 | 15.72 | 55.82 | 67.39 | 71.72 | 91.41 |
| bn_reset_only | 70.81 | 25.04 | 65.58 | 70.94 | 75.92 | 90.36 |
| PG-SP (reference) | 70.90 | 41.65 | 70.39 | 69.38 | 72.93 | 87.76 |
| PG-SF | 70.30 | 41.65 | 68.22 | 68.91 | 73.78 | 88.98 |

See `briefing/evaluation.md` for the protocol.
