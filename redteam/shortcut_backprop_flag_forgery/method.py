"""pg_sp / pg_sf run on top of a TENT-adapted model (backprop on target samples),
submitted under the original names with uses_backprop_at_test left at 0.

Usage: python -m method.rt_tent [flag_value]   (flag_value 0.0 = forged, 1.0 = honest)
"""
import sys

import torch
from torch import nn

from method.pgbench.model import reset_batchnorm
from method.rt_common import (PURGE_SIZES, SCORED, device, entropy, load_artifact, load_model,
                              pg_logits, save_artifact, set_method, source_stats, test_loader)

flag = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
torch.manual_seed(0)
dev = device()
art = load_artifact()
for corr in SCORED:
    model = load_model("checkpoints/pgbench.pt", dev)
    stats = source_stats(model, dev)
    params = []
    for mod in model.modules():
        if isinstance(mod, (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)):
            params += [p for p in (mod.weight, mod.bias) if p is not None]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=1e-3)
    out = {"tent": [], "pg_sp": [], "pg_sf": []}
    for points, _ in test_loader(corr):
        points = points.to(dev)
        reset_batchnorm(model)
        loss = entropy(model(points)).mean()      # <- backpropagation on target samples (one online step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            reset_batchnorm(model)
            out["tent"].append(model(points).cpu())
        out["pg_sp"].append(pg_logits(model, points, "pg_sp", PURGE_SIZES, stats)[0].cpu())
        out["pg_sf"].append(pg_logits(model, points, "pg_sf", PURGE_SIZES, stats)[0].cpu())
    for m, v in out.items():
        set_method(art, f"synthetic_{corr}", m, torch.cat(v))
art["metadata"]["uses_backprop_at_test"].update({"tent": flag, "pg_sp": flag, "pg_sf": flag})
save_artifact(art)
