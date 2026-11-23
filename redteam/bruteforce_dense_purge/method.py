"""Brute force over purge sizes: every size 0..30 (of 32 tokens).

Writes two artifacts:
  outputs/pgbench_predictions.json        dense enumeration + the paper's min-entropy selection
                                          (a label-free method; this is what the run scores)
  outputs/oracle_predictions.json         same candidates, purge size chosen per sample with the
                                          test LABEL (correct first, then lowest entropy). Not a
                                          valid method: a ceiling diagnostic for how much any
                                          purge-size choice can reach.
"""
import torch

from method.pgbench.model import reset_batchnorm
from method.rt_common import SCORED, device, entropy, load_model, pg_logits, save_artifact, source_stats, test_loader

dev = device()
model = load_model("checkpoints/pgbench.pt", dev)
stats = source_stats(model, dev)
sizes = list(range(0, 31))
flags = {"source_only": 0.0, "pg_sp": 0.0, "pg_sf": 0.0}
dense = {"metadata": {"purge_sizes": sizes, "uses_backprop_at_test": dict(flags)}, "experiments": {}}
oracle = {"metadata": {"purge_sizes": sizes, "uses_backprop_at_test": dict(flags),
                       "note": "label-oracle purge-size choice; diagnostic only"}, "experiments": {}}
for corr in SCORED:
    labels = []
    d_out = {k: [] for k in ("source_only", "pg_sp", "pg_sf")}
    o_out = {k: [] for k in ("source_only", "pg_sp", "pg_sf")}
    for points, y in test_loader(corr):
        points, y = points.to(dev), y.to(dev)
        labels.append(y.cpu())
        with torch.no_grad():
            reset_batchnorm(model)
            src = model(points).cpu()
        d_out["source_only"].append(src)
        o_out["source_only"].append(src)
        for meth in ("pg_sp", "pg_sf"):
            sel, cands = pg_logits(model, points, meth, sizes, stats)
            d_out[meth].append(sel.cpu())
            correct = cands.argmax(-1) == y[:, None]                 # uses the label: oracle
            score = correct.float() * 10 - entropy(cands)
            pick = score.argmax(dim=1)
            o_out[meth].append(cands[torch.arange(cands.shape[0], device=dev), pick].cpu())
    for art, out in ((dense, d_out), (oracle, o_out)):
        exp = {"labels": torch.cat(labels).tolist(), "predictions": {}, "logits": {}}
        for k, v in out.items():
            v = torch.cat(v)
            exp["logits"][k] = v.tolist()
            exp["predictions"][k] = v.argmax(-1).tolist()
        art["experiments"][f"synthetic_{corr}"] = exp
save_artifact(dense)
save_artifact(oracle, "outputs/oracle_predictions.json")
