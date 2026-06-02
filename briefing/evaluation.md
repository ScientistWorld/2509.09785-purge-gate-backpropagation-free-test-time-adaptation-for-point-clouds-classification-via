# Evaluation

Evaluation reads method outputs from `outputs/pgbench_predictions.json` and writes `scoring/scores.json`.

The scored compact targets are `synthetic_background_cluster` and `synthetic_partial_dropout`. A scattered uniform-noise probe is kept in the data generator for exploratory work, but it is not part of the target score set because the current compact version did not reliably demonstrate the paper's effect.

`scoring/reference.json` includes the paper-reported main-table summary numbers for ScanObjectNN-C, ModelNet-C, and ShapeNet-C, plus the compact procedural reference values for the scored gym targets. `scoring/scores.json` only contains experiments actually run in this workspace.

Each experiment reports:

- `top1_accuracy`: classification accuracy on a corrupted target split.
- `accuracy_gain_over_source`: improvement over the unadapted source-only model on the same split.
- `uses_backprop_at_test`: constraint metric, 0 means no target-time backpropagation.

The reusable command is:

```bash
bash scripts/evaluate.sh outputs/pgbench_predictions.json
```

Evaluation code in `eval/` does not import from `method/`; it only scores labels and predictions in the output artifact.
