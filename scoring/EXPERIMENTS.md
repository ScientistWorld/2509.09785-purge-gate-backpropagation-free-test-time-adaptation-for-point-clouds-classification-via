# Experiments

All experiments use the same frozen ModelNet40 classifier and the same unlabeled, episodic target
stream (batches of 32 clouds of one domain, each batch predicted on its own, no gradients). The hidden
test scores half of the ModelNet40-C shapes; the dev split (`scripts/evaluate_train.sh`) scores the
other half with the same protocol.

- **`modelnet40c_noise`** - can the classifier be kept accurate when target clouds contain points that
  do not belong to the object surface (jittered points, displaced points, duplicated points, scattered
  background points)? Scored by mean accuracy over the five corruptions, the worst of the five, and
  class-balanced accuracy.
- **`modelnet40c_density`** - same question when parts of the object are missing or sampled unevenly
  (occlusion, LiDAR-like scanning, cut-out regions, density changes).
- **`modelnet40c_transform`** - same question when the whole object is geometrically deformed (rotation,
  shear, smooth free-form and radial-basis distortions).
- **`modelnet40_clean`** (constraint) - adaptation must not cost accuracy on uncorrupted inputs from the
  source distribution. A method that helps under shift by damaging in-distribution predictions loses here.

Two fixed baselines appear in every experiment, computed by the evaluator: `source_only` (the classifier
as trained) and `bn_reset_only` (BatchNorm layers use each target batch's statistics). Methods that use
gradients, other batches of the stream, or produce invalid outputs are scored as failed (0 everywhere).
