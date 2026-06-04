# Targets

Optimize top-1 accuracy on:

- `synthetic_background_cluster`
- `synthetic_partial_dropout`

For every experiment, also report the gain over `source_only` and keep `uses_backprop_at_test` at 0 for methods claiming backpropagation-free test-time adaptation.

The canonical score file is `scoring/scores.json`, written by `scripts/evaluate.sh` from `outputs/pgbench_predictions.json`. `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` additionally produce deterministic stratified half-split diagnostics in `scoring/scores_train.json` and `scoring/scores_test.json`; these are guardrails for overfitting the compact benchmark, not separate paper targets.

`scoring/reference.json` includes near-zero-weight paper-table context entries for ScanObjectNN-C, ModelNet-C, and ShapeNet-C because the validator requires positive experiment weights. Future full-scale reproductions may emit scores for those entries and assign them substantive weight, but the current gym concentrates scoring weight on the two runnable compact targets.
