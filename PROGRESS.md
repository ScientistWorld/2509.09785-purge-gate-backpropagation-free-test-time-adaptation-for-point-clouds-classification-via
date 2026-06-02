# Progress

## What Works

- Paper analysis is complete for the core claim.
- Official code is vendored in `method/Purge-Gate`.
- Compact runnable implementation is in `method/pgbench`.
- Evaluation is separated in `eval/` and reads prediction artifacts only.

## Results Achieved

No compute job has completed yet. The current milestone remains `none`.

## Deviations From Paper

The paper evaluates on ModelNet40-C, ShapeNet-C, and ScanObjectNN-C with PointMAE/MATE checkpoints. The compact benchmark uses deterministic procedural point clouds because the large Google Drive datasets/checkpoints are external assets. The algorithmic procedure is preserved: point-token grouping, transformer attention, source-prototype or CLS-token ranking, fixed-count token purging, entropy purge-size selection, and no target-time backpropagation.

## What Remains

- Run the submitted job to train and evaluate the compact benchmark.
- Inspect `scoring/scores.json`; if PG does not improve over source-only, adjust the benchmark scale or training settings and resubmit.
