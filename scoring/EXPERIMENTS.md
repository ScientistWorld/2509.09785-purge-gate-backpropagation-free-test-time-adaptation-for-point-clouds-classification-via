# Experiments

All experiments use the same frozen ModelNet40 classifier and the same unlabeled, episodic target
stream (batches of 32 clouds of one domain, each batch predicted on its own, no gradients). The hidden
test scores half of the ModelNet40-C shapes; the dev split (`scripts/evaluate_train.sh`) scores the
other half with the same protocol.

- **`modelnet40c`** - can the classifier be kept accurate under the 15 ModelNet40-C corruptions? These
  are points that do not belong to the object surface (jittered, displaced, duplicated or scattered
  background points), missing or unevenly sampled parts (occlusion, LiDAR-like scanning, cut-out regions,
  density changes), and whole-object deformations (rotation, shear, smooth distortions). Scored by the
  mean accuracy over the 15 corruptions (the benchmark's standard number), by the accuracy on the worst
  corruption (a method must not leave one kind of shift unsolved or trade one corruption for another),
  and by class-balanced accuracy.
- **`modelnet40_clean`** (constraint) - adaptation must not cost accuracy on uncorrupted inputs from the
  source distribution. A method that helps under shift by damaging in-distribution predictions loses here.

Two fixed baselines appear in every experiment, computed by the evaluator: `source_only` (the classifier
as trained) and `bn_reset_only` (BatchNorm layers use each target batch's statistics). Methods that use
gradients, other batches of the stream, or produce invalid outputs are scored as failed (0 everywhere).
Per-family (noise / density / transformation) and per-corruption accuracies are reported under
`details` in the score files for analysis; they are not scored separately.
