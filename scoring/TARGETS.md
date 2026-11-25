# Targets

Ranked file: `scoring/scores_test.json`, written by `scripts/evaluate_test.sh` (hidden split). Development
file: `scoring/scores_train.json`, written by `scripts/evaluate_train.sh` (dev split, same protocol).

| experiment | weight | metrics (coefficient) | reference PG-SP, hidden split | paper PG-SP, Table 2 (all shapes) |
|---|---|---|---|---|
| `modelnet40c` | 0.9 | `top1_accuracy` (1.0), `worst_corruption_accuracy` (0.3), `class_balanced_accuracy` (0.3) | 70.90 / 41.65 / 66.59 | 68.93 / 28.12 / - |
| `modelnet40_clean` (constraint) | 0.1 | `top1_accuracy` (1.0), `class_balanced_accuracy` (0.3) | 87.76 / 84.04 | not reported |

Fixed baselines on the hidden split (computed by the evaluator):

| | `modelnet40c` top1 / worst / balanced | `modelnet40_clean` top1 / balanced |
|---|---|---|
| `source_only` | 64.98 / 15.72 / 60.69 | 91.41 / 87.86 |
| `bn_reset_only` | 70.81 / 25.04 / 66.50 | 90.36 / 85.95 |

All metrics are higher-is-better accuracies in %. `modelnet40c` is the paper's benchmark (Table 2): the
mean over the 15 corruptions at severity 5, the lowest of the 15, and the class-balanced accuracy.
Constraint: clean accuracy, plus the hard constraints enforced by the evaluator (no backpropagation,
episodic batches, valid outputs, untouched inputs), whose violation scores every metric 0.

The paper's numbers use MATE's PointMAE checkpoint on all 2468 shapes. This gym uses Point-MAE's public
checkpoint of the same architecture on the hidden half, so the numbers are on the same scale but not
identical. The public checkpoint is more robust without adaptation (`source_only` 64.98 here vs 54.16 in
the paper), so the paper's +14.8 gain over source-only appears here as +5.9.
