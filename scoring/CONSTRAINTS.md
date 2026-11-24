# Constraints

Enforced by the evaluators (a violation scores the method 0 in every metric of every experiment):

- **No backpropagation at test time.** `Tensor.backward`, `torch.autograd.backward` and
  `torch.autograd.grad` raise inside the method's processes. Do not work around this.
- **Episodic batches.** Each 32-cloud batch is predicted from that batch alone: no statistics, caches or
  memory carried across batches of the target stream, no look-ahead. Six batches are re-run on their own
  and must reproduce >= 99% of the stream predictions, so a method must be deterministic per batch.
- **Valid output.** `predict.sh` exits 0 and writes finite `logits` of shape (clouds, 40) in stream order.
- **Untouched inputs.** The ModelNet40-C inputs (dev files, and the decrypted hidden-test files) and the
  classifier checkpoint in `data/downloads/` must match their pinned checksums.

Checked by review (not enforceable by the evaluator):

- **Frozen source model.** Use the provided classifier weights (`data/backbone.py`,
  `data/downloads/point_mae/modelnet_1k.pth`) without fine-tuning, retraining, distilling or replacing
  them, and without adding parameters trained on corrupted data. Computing statistics, prototypes or
  other quantities from the clean source training data with the frozen model is allowed.
- **No target labels.** The dev labels (`eval/train/dev_split.json`) are for measuring and for choosing a
  handful of hyperparameters by hand; do not fit parameters on them, and do not use ModelNet40 /
  ModelNet40-C test labels obtained elsewhere (both are public; embedding them is cheating).
- **No reading of evaluator files** (`eval/`) from the method, and no reading of the target input files
  (`data/downloads/modelnet40_c*`): target clouds reach the method only through the evaluator's stream.
  Do not store target clouds (or features of them) in `method/` either.
- Same inputs for every method: the method may resample or filter the points of a cloud it is given, but
  it receives exactly the evaluator's stream.
