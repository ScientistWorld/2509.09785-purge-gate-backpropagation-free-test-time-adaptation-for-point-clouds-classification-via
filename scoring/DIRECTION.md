# Direction

Improve label-free, gradient-free, episodic test-time adaptation of a frozen point-cloud transformer.

Where the reference falls short (hidden split):

- Its gains over BatchNorm-statistics adaptation (`bn_reset_only`) come almost entirely from corruptions
  that add off-surface points: background 50.7 vs 25.0 %, impulse 79.4 vs 70.7 %. On the density and
  transformation corruptions, and on clean inputs, it is below `bn_reset_only` (family means 69.4 / 72.9
  vs 70.9 / 75.9 %, clean 87.8 vs 90.4 %): the per-sample choice of how much to remove often removes
  useful information. A per-sample label oracle over the same candidates reaches roughly 81 / 77 / 81 /
  94 % (noise / density / transformation / clean), so the candidates often contain the right answer.
- Lowest corruptions: lidar (41.7 %), occlusion (45.8 %), background (50.7 %), rotation (54.2 %).

Promising directions: better token-shift scores, better (calibrated or abstaining) selection among
candidate adaptations, combining several groupings or views of the same cloud, adapting the token set at
more than one depth, and normalisation-level adaptation that stays within one batch.

Out of scope: training or fine-tuning the classifier (on any data), training anything on corrupted data
or on target labels, using information from other batches, backpropagation, reading the target input
files or evaluator files from the method, or memorising public test data or labels.
