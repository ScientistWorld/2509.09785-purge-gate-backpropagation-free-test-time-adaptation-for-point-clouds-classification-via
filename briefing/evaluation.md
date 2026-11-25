# Evaluation

## How a method is run

A method is a directory `method/<name>/` containing an executable `predict.sh`. The evaluator calls

```bash
bash method/<name>/predict.sh <input.npz> <output.npz>
```

from the workspace root, once for the whole target stream (and once more for a short re-run, below).

- `<input.npz>` holds `num_batches` and arrays `points_00000`, `points_00001`, ... Each array is one
  target batch, shape `(n, P, 3)` float32, with `n = 32` (the last batch of a domain has 18) and `P`
  between 649 and 2048 depending on the corruption. All clouds in a batch come from the same target
  domain; batches of all 16 domains are shuffled together. No domain names, no labels. The points
  of each cloud are in a fixed random order (the evaluator shuffles them), so the position of a point
  carries no information.
- `<output.npz>` must hold `logits`: float array `(total clouds, 40)`, rows in stream order (batch 0
  first). The prediction is the argmax of each row; only the argmax is scored.

Every method directory on disk is scored; the names `source_only` and `bn_reset_only` are reserved.
Target clouds reach a method only through `<input.npz>`: a method must not read the target input
files under `data/downloads/modelnet40_c*` (the hidden-test half there is encrypted anyway).

## Rules enforced by the evaluator (a violation scores the method 0 everywhere)

- `predict.sh` exits with code 0 and writes finite logits of the right shape.
- **No backpropagation**: in the method's Python processes `Tensor.backward`, `torch.autograd.backward`
  and `torch.autograd.grad` raise an error.
- **Episodic batches**: after every method has processed the full stream, six of its batches are
  re-run on their own (in a fresh process, with the full stream and the earlier outputs removed);
  their predictions must agree (>= 99%) with those made inside the full stream. A method must therefore
  be deterministic for a given batch (seed any randomness from the batch itself) and must not use
  other batches.
- Target inputs and the classifier checkpoint must match pinned SHA-256 sums.

## Splits

- `scripts/evaluate_train.sh` - dev split: half of the 1234+1234 ModelNet40-C shapes (class-stratified),
  inputs in `data/downloads/modelnet40_c/`, labels in `eval/train/dev_split.json`. Writes
  `scoring/scores_train.json`. `--methods a,b` limits the
  run to some methods (needs a GPU; about a minute per method).
- `scripts/evaluate_test.sh` - hidden split: the other half of the shapes (inputs encrypted in
  `data/downloads/modelnet40_c_hidden/`), its own stream order, same protocol, labels not shipped.
  Writes `scoring/scores_test.json`. This is what ranks submissions.

Both evaluators also score two fixed baselines computed with their own copy of the frozen classifier:
`source_only` (no adaptation) and `bn_reset_only` (BatchNorm layers normalise with each batch's own
statistics, nothing else changes).

## Experiments and metrics (all in %)

| experiment | target domains | metrics |
|---|---|---|
| `modelnet40c` | the 15 corruptions: uniform, gaussian, impulse, upsampling, background, occlusion, lidar, density_inc, density, cutout, rotation, shear, distortion, distortion_rbf, distortion_rbf_inv | `top1_accuracy` (mean over the 15), `worst_corruption_accuracy` (min over them), `class_balanced_accuracy` (mean per-class recall, averaged over the 15) |
| `modelnet40_clean` | uncorrupted test shapes | `top1_accuracy`, `class_balanced_accuracy` |

Weights and coefficients are in `scoring/reference.json` (0.9 for `modelnet40c`, 0.1 for clean;
coefficients 1.0 for top-1, 0.3 for worst-corruption and class-balanced accuracy). `scores_*.json` also
carry per-family and per-domain accuracies and each method's status under `details`.
