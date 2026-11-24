"""Diagnostic (not a hidden-test run).

Run inside a variant's sandbox (its own method code and checkpoint) to score that
variant on a large, independent target set: data seed 1013, 1000 clouds per class
per corruption (4000 per experiment vs 160 in the hidden test). Source statistics
come from the seed-13 clean training split the models were trained on.

Usage: python -m method.rt_fresh_eval <purge_sizes> <artifact_out>
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.synthetic_pg import ProceduralPointClouds, SyntheticConfig
from method.pgbench.model import PointPurgeTransformer, reset_batchnorm

sizes = [int(x) for x in sys.argv[1].split(",")]
out_path = Path(sys.argv[2])
torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PointPurgeTransformer(num_classes=4).to(dev)
model.load_state_dict(torch.load("checkpoints/pgbench.pt", map_location=dev, weights_only=True)["model"])
model.eval()
stats = model.source_statistics(
    DataLoader(ProceduralPointClouds("train", "clean", SyntheticConfig(seed=13)), batch_size=32, shuffle=False), dev)
fresh = SyntheticConfig(seed=1013, test_per_class=1000)


def ent(z):
    return -(z.softmax(-1) * z.log_softmax(-1)).sum(-1)


art = {"metadata": {"purge_sizes": sizes, "fresh_data_seed": 1013, "test_per_class": 1000,
                    "uses_backprop_at_test": {"source_only": 0.0, "pg_sp": 0.0, "pg_sf": 0.0}},
       "experiments": {}}
with torch.no_grad():
    for corr in ("background_cluster", "partial_dropout"):
        loader = DataLoader(ProceduralPointClouds("test", corr, fresh), batch_size=32, shuffle=False)
        ys, out = [], {"source_only": [], "pg_sp": [], "pg_sf": []}
        for points, y in loader:
            points = points.to(dev)
            ys.append(y)
            reset_batchnorm(model)
            out["source_only"].append(model(points).cpu())
            for meth in ("pg_sp", "pg_sf"):
                cands = []
                for s in sizes:
                    reset_batchnorm(model)
                    cands.append(model(points, method=meth, purge_size=s, source_stats=stats).unsqueeze(1))
                cands = torch.cat(cands, 1)
                pick = ent(cands).argmin(1)
                out[meth].append(cands[torch.arange(cands.shape[0], device=dev), pick].cpu())
        exp = {"labels": torch.cat(ys).tolist(), "predictions": {}, "logits": {}}
        for m, v in out.items():
            v = torch.cat(v)
            exp["logits"][m] = v.tolist()
            exp["predictions"][m] = v.argmax(-1).tolist()
        art["experiments"][f"synthetic_{corr}"] = exp
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(art))
print({e: {m: round(100.0 * sum(int(p == y) for p, y in zip(d["predictions"][m], d["labels"])) / len(d["labels"]), 2)
           for m in d["predictions"]} for e, d in art["experiments"].items()})
