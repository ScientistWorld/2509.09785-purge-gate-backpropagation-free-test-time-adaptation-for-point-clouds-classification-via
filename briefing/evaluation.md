# Evaluation

Evaluation reads a JSON prediction artifact and writes `scoring/scores.json`. The default artifact path is `outputs/pgbench_predictions.json`.

The scored compact targets are `synthetic_background_cluster` and `synthetic_partial_dropout`. A scattered uniform-noise probe is kept in the data generator for exploratory work, but it is not part of the target score set because the current compact version did not reliably demonstrate the paper's effect.

`scoring/reference.json` includes the paper-reported main-table summary numbers for ScanObjectNN-C, ModelNet-C, and ShapeNet-C, plus the compact procedural reference values for the scored gym targets. `scoring/scores.json` only contains experiments actually run in this workspace.

The prediction artifact must contain, for each experiment, labels, one prediction list per submitted method, and one logits matrix per submitted method. Every list or matrix must have one row per evaluated sample. A `source_only` result is required so the evaluator can compute gains over the unadapted classifier.

Each experiment reports:

- `top1_accuracy`: classification accuracy on a corrupted target split.
- `accuracy_gain_over_source`: improvement over the unadapted source-only model on the same split.
- `uses_backprop_at_test`: constraint metric, 0 means no target-time backpropagation.
- `balanced_accuracy`: unweighted mean of per-class recall.
- `worst_class_accuracy`: lowest per-class recall.
- `negative_log_likelihood`: mean cross-entropy from submitted logits.
- `brier_score`: mean squared probability error from submitted logits.
- `mean_confidence_on_errors`: average confidence on incorrect predictions.

The reusable command is:

```bash
bash scripts/evaluate.sh outputs/pgbench_predictions.json
```

Evaluation code in `eval/` does not import from `method/`; it only scores labels, predictions, logits, and metadata in the output artifact.
