# Targets

Ranked file: `scoring/scores_test.json`, written by `scripts/evaluate_test.sh` (hidden split). Development
file: `scoring/scores_train.json`, written by `scripts/evaluate_train.sh` (dev split, same protocol).

| experiment | weight | metrics (coefficient) | reference PG-SP, hidden split (top1 / worst / balanced) | paper PG-SP, all shapes, Table 2 (top1 / worst) |
|---|---|---|---|---|
| `modelnet40c_noise` | 0.3 | top1_accuracy (1.0), worst_corruption_accuracy (0.3), class_balanced_accuracy (0.3) | 70.76 / 52.92 / 64.20 | 65.95 / 28.12 |
| `modelnet40c_density` | 0.3 | same | 69.48 / 42.22 / 67.52 | 69.25 / 48.99 |
| `modelnet40c_transform` | 0.3 | same | 72.54 / 53.24 / 67.66 | 71.60 / 56.97 |
| `modelnet40_clean` (constraint) | 0.1 | top1_accuracy (1.0), class_balanced_accuracy (0.3) | 87.76 / - / 84.26 | not reported |

All metrics are higher-is-better accuracies in %. Benefit: the three corruption families (the paper's
15-corruption ModelNet40-C mean, grouped by corruption family). Constraint: clean accuracy, plus the hard
constraints enforced by the evaluator (no backpropagation, episodic batches, valid outputs, untouched
inputs), whose violation scores every metric 0.

The paper's numbers use MATE's PointMAE checkpoint on all 2468 shapes; this gym uses Point-MAE's public
checkpoint of the same architecture on the hidden half, so they are on the same scale but not identical.
