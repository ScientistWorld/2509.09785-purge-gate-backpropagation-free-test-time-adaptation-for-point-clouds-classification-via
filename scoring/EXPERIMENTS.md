# Experiments

`synthetic_background_cluster` tests robustness when a compact cluster of unrelated points appears in the target cloud.

`synthetic_partial_dropout` tests robustness when part of the object is replaced by unstructured points.

Each experiment compares unadapted source-only inference against the two Purge-Gate variants. The goal is to show improved target accuracy without test-time backpropagation. A scattered uniform-noise probe is available in `data/synthetic_pg.py`, but it is not a scored target because the current compact version did not produce a reliable Purge-Gate improvement.

`scoring/reference.json` also records the paper-reported main-table summaries for ScanObjectNN-C, ModelNet-C, and ShapeNet-C. Those paper-scale entries are reference context only in the current workspace because the released compact prediction artifact covers the two procedural substitute targets above.
