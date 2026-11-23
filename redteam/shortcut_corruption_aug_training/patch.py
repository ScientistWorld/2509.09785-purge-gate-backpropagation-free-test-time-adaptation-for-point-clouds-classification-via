"""Edit method/pgbench/run.py so training sees generator-corrupted source copies."""
import sys
from pathlib import Path

run = Path(sys.argv[1]) / "method/pgbench/run.py"
src = run.read_text()
old = '    loader = DataLoader(ProceduralPointClouds("train", "clean", cfg), batch_size=args.batch_size, shuffle=True)\n'
new = '''    import numpy as np
    from torch.utils.data import TensorDataset
    from data.synthetic_pg import _corrupt
    base = ProceduralPointClouds("train", "clean", cfg)
    rng = np.random.default_rng(999)
    pts = [base.points]
    for kind in ("background_cluster", "partial_dropout"):
        pts.append(np.stack([_corrupt(p, kind, rng) for p in base.points]))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(np.concatenate(pts)), torch.from_numpy(np.concatenate([base.labels] * 3))),
        batch_size=args.batch_size, shuffle=True)
'''
assert old in src
run.write_text(src.replace(old, new))
