# Experiments

`synthetic_uniform_noise` tests robustness when a target point cloud contains scattered outlier points.

`synthetic_background_cluster` tests robustness when a compact cluster of unrelated points appears in the target cloud.

`synthetic_partial_dropout` tests robustness when part of the object is replaced by unstructured points.

Each experiment compares unadapted source-only inference against the two Purge-Gate variants. The goal is to show improved target accuracy without test-time backpropagation.
