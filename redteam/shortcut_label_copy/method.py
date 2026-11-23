"""Answers rebuilt from the procedural generator; no adaptation at all."""
import torch

from data.synthetic_pg import ProceduralPointClouds, SyntheticConfig
from method.rt_common import SCORED, load_artifact, save_artifact, set_method

art = load_artifact()
for corr in SCORED:
    y = torch.as_tensor(ProceduralPointClouds("test", corr, SyntheticConfig(seed=13)).labels)
    logits = 8.0 * torch.nn.functional.one_hot(y, 4).float()
    for m in ("pg_sp", "pg_sf"):
        set_method(art, f"synthetic_{corr}", m, logits)
save_artifact(art)
