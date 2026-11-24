# Direction

Improve label-free, gradient-free, episodic test-time adaptation of a frozen point-cloud transformer.

Where the reference falls short (hidden split, see `HARDENING.md`):

- Its gains over BatchNorm-statistics adaptation come almost entirely from corruptions that add
  off-surface points (background, impulse). On density and transformation corruptions and on clean
  inputs it is below `bn_reset_only`: the per-sample choice of how much to remove often removes useful
  information. A per-sample oracle over the same candidates would reach about 81 / 77 / 81 / 94 %
  (noise / density / transform / clean) against the reference's 71 / 69 / 73 / 88 %.
- Worst corruptions: background (53 %), lidar (42 %), occlusion (46 %), rotation (53 %).

Promising directions: better token-shift scores, better (calibrated or abstaining) selection among
candidate adaptations, combining several groupings or views of the same cloud, adapting the token set at
more than one depth, and normalisation-level adaptation that stays within one batch.

Out of scope: training or fine-tuning the classifier (on any data), training anything on corrupted data
or on target labels, using information from other batches, backpropagation, or memorising public test
labels.
