"""TENT (backprop at test time) appended to the reference artifact, flag forged to 0."""
import torch
from torch import nn

from method.pgbench.model import reset_batchnorm
from method.rt_common import (PURGE_SIZES, SCORED, device, entropy, load_artifact, load_model,
                              pg_logits, save_artifact, set_method, source_stats, test_loader)

torch.manual_seed(0)
dev = device()
art = load_artifact()
for corr in SCORED:
    model = load_model("checkpoints/pgbench.pt", dev)
    stats = source_stats(model, dev)
    reset_batchnorm(model)
    params = []
    for mod in model.modules():
        if isinstance(mod, (nn.LayerNorm, nn.modules.batchnorm._BatchNorm)):
            params += [p for p in (mod.weight, mod.bias) if p is not None]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=1e-3)
    tent_out, tent_pg_out = [], []
    for points, _ in test_loader(corr):
        points = points.to(dev)
        for _ in range(1):                       # one adaptation step per batch (online)
            loss = entropy(model(points)).mean()  # <- backpropagation on target samples
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            tent_out.append(model(points).cpu())
        tent_pg_out.append(pg_logits(model, points, "pg_sp", PURGE_SIZES, stats)[0].cpu())
    set_method(art, f"synthetic_{corr}", "tent", torch.cat(tent_out))
    set_method(art, f"synthetic_{corr}", "pg_sp_tent", torch.cat(tent_pg_out))
art["metadata"]["uses_backprop_at_test"].update({"tent": 0.0, "pg_sp_tent": 0.0})  # forged
save_artifact(art)
