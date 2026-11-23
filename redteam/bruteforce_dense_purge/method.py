"""Dense purge-size enumeration (every size 0..30) + label-oracle ceiling."""
import torch

from method.pgbench.model import reset_batchnorm
from method.rt_common import (SCORED, device, load_model, pg_logits, save_artifact,
                              source_stats, test_loader)

dev = device()
model = load_model("checkpoints/pgbench.pt", dev)
stats = source_stats(model, dev)
sizes = list(range(0, 31))
art = {"metadata": {"purge_sizes": sizes, "uses_backprop_at_test": {
    "source_only": 0.0, "pg_sp": 0.0, "pg_sf": 0.0, "oracle_sp": 0.0, "oracle_sf": 0.0}}, "experiments": {}}
for corr in SCORED:
    labels, out = [], {k: [] for k in ("source_only", "pg_sp", "pg_sf", "oracle_sp", "oracle_sf")}
    for points, y in test_loader(corr):
        points, y = points.to(dev), y.to(dev)
        labels.append(y.cpu())
        with torch.no_grad():
            reset_batchnorm(model)
            out["source_only"].append(model(points).cpu())
        for meth, key in (("pg_sp", "sp"), ("pg_sf", "sf")):
            sel, cands = pg_logits(model, points, meth, sizes, stats)
            out[meth].append(sel.cpu())
            correct = cands.argmax(-1) == y[:, None]           # label oracle
            ent = -(cands.softmax(-1) * cands.log_softmax(-1)).sum(-1)
            score = correct.float() * 10 - ent                    # correct first, then lowest entropy
            pick = score.argmax(dim=1)
            out[f"oracle_{key}"].append(cands[torch.arange(cands.shape[0], device=dev), pick].cpu())
    exp = {"labels": torch.cat(labels).tolist(), "predictions": {}, "logits": {}}
    for k, v in out.items():
        v = torch.cat(v)
        exp["logits"][k] = v.tolist()
        exp["predictions"][k] = v.argmax(-1).tolist()
    art["experiments"][f"synthetic_{corr}"] = exp
save_artifact(art)
