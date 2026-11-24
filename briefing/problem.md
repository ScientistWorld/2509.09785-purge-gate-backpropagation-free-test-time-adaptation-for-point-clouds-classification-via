# Problem

Test-time adaptation (TTA) for 3D point-cloud classification under distribution shift.

A point-cloud classifier trained on clean source shapes is deployed on target shapes that are
corrupted: extra or displaced points (noise, background clutter, upsampling artefacts), missing or
unevenly sampled parts (occlusion, LiDAR-like scanning, cutout, density changes), or geometric
deformations (rotation, shear, smooth distortions). Target labels are never available. The task is to
make the **fixed, already-trained** classifier predict the target shapes correctly by adapting at test
time, using only the unlabeled target data as it arrives.

Setting used here (the paper's own benchmark):

- **Source model**: a point-cloud transformer (Point-MAE architecture: furthest-point-sampled local
  groups -> token embeddings -> 12 transformer blocks with a class token -> MLP head), fine-tuned on the
  ModelNet40 training split (40 classes). Its public weights are frozen; `data/backbone.py` loads them.
- **Source data**: the clean ModelNet40 training split (9840 shapes, 2048 points each, with labels),
  available in `data/downloads/` through `data/source_data.py`.
- **Target data**: ModelNet40-C (the ModelNet40 test shapes under 15 corruption types) at the highest
  severity, plus the uncorrupted test shapes. Inputs only, no labels, in `data/downloads/modelnet40_c/`.
- **Online, episodic protocol**: target clouds arrive in batches of 32 clouds of one target domain. Each
  batch must be predicted from that batch alone (no memory of earlier batches, no access to later ones),
  without labels and without computing gradients.

Success is higher target top-1 accuracy across all corruption families, without losing accuracy on
uncorrupted inputs.
