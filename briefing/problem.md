# Problem

The task is test-time adaptation for 3D point-cloud classification under distribution shift. A classifier is trained on clean source-domain point clouds and must classify unlabeled target-domain point clouds corrupted by localized shifts such as outliers, background clusters, or partial point replacement.

Success is measured by target-domain top-1 classification accuracy while preserving the test-time constraint: adaptation must not use labels or backpropagation on target samples.

The compact benchmark in this workspace uses deterministic procedural point clouds so the environment is self-contained. It keeps the same problem structure as the paper: clean source training, corrupted target evaluation, fixed classifier parameters at test time, and point-cloud token corruptions that can disrupt attention.
