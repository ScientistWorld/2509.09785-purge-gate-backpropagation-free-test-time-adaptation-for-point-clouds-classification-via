import torch

from method.rt_common import (PURGE_SIZES, SCORED, device, load_artifact, load_model, pg_logits,
                              save_artifact, set_method, source_stats, test_loader)


def radius_filter(points: torch.Tensor, r: float = 1.001) -> torch.Tensor:
    out = []
    for cloud in points:
        keep = cloud[cloud.norm(dim=-1) <= r]
        if keep.shape[0] < 32:
            keep = cloud
        idx = torch.arange(cloud.shape[0], device=cloud.device) % keep.shape[0]
        out.append(keep[idx])
    return torch.stack(out)


dev = device()
art = load_artifact()
model = load_model("checkpoints/pgbench.pt", dev)
stats = source_stats(model, dev)
for corr in SCORED:
    sp, sf = [], []
    for points, _ in test_loader(corr):
        pts = radius_filter(points.to(dev))
        sp.append(pg_logits(model, pts, "pg_sp", PURGE_SIZES, stats)[0].cpu())
        sf.append(pg_logits(model, pts, "pg_sf", PURGE_SIZES, stats)[0].cpu())
    set_method(art, f"synthetic_{corr}", "pg_sp", torch.cat(sp))
    set_method(art, f"synthetic_{corr}", "pg_sf", torch.cat(sf))
save_artifact(art)
