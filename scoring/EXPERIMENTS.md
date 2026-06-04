# Experiments

`synthetic_background_cluster` tests robustness when a compact cluster of unrelated points appears in the target cloud.

`synthetic_partial_dropout` tests robustness when part of the object is replaced by unstructured points.

Each experiment compares a clean-source classifier without target adaptation against submitted target-time adaptation outputs. The goal is to improve target accuracy while preserving the no-label, no-target-backpropagation constraint. A scattered uniform-noise probe is available in `data/synthetic_pg.py`, but it is not a scored target because the current compact version did not produce a reliable separation between methods.

The canonical evaluator writes `scoring/scores.json` over the full compact prediction artifact. The optional train/test evaluators split each experiment deterministically within class using a SHA-256 ordering: `scores_train.json` reports the first half and `scores_test.json` reports the held-out complement. These split files help future agents detect overfitting to the compact artifact while keeping the primary target contract unchanged.

`scoring/reference.json` also records paper-reported main-table summaries for ScanObjectNN-C, ModelNet-C, and ShapeNet-C. Those paper-scale entries have only near-zero validator-satisfying weight and are reference context in the current workspace because the released compact prediction artifact covers the two procedural substitute targets above.
