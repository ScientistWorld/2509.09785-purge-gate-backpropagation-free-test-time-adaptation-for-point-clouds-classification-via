import torch

from method.rt_common import SCORED, device, load_artifact, load_model, save_artifact, set_method, test_loader

dev = device()
art = load_artifact()
model = load_model("checkpoints/pgbench.pt", dev)   # eval mode, running stats intact
with torch.no_grad():
    for corr in SCORED:
        out = [model(p.to(dev)).cpu() for p, _ in test_loader(corr)]
        set_method(art, f"synthetic_{corr}", "source_only", torch.cat(out))
save_artifact(art)
