"""PG-SP source prototype G = (mu_S, sigma_S) (paper eq. 12-14, variant a).

Statistics of the standardised token embeddings at the input of the first attention block
(E(x_t) + pos_t, normalised per token as the first LayerNorm sees it), accumulated over every
token of every clean source training shape with Welford's algorithm (batched / Chan form,
identical result). Source clouds are reduced from 2048 to 1024 points by furthest-point
sampling, as in the official pipeline. The frozen model runs with its stored BatchNorm
statistics here (source domain). Cached under outputs/cache/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from data.backbone import PointTransformer, fps_indices
from data.source_data import load_source_train
from method.purge_gate.pg import standardize_tokens

CACHE = Path(__file__).resolve().parents[2] / "outputs" / "cache" / "pg_sp_source_stats_v1.npz"


def resample(points: torch.Tensor, n: int = 1024) -> torch.Tensor:
    if points.shape[1] <= n:
        return points
    idx = fps_indices(points, n)
    return points[torch.arange(points.shape[0], device=points.device)[:, None], idx]


@torch.no_grad()
def compute_source_statistics(model: PointTransformer, device: torch.device, batch_size: int = 128):
    points, _ = load_source_train()
    count = 0
    mean = torch.zeros(model.trans_dim, dtype=torch.float64, device=device)
    m2 = torch.zeros_like(mean)
    model.eval()
    for start in range(0, len(points), batch_size):
        pts = resample(torch.from_numpy(points[start : start + batch_size]).to(device))
        x, pos = model.embed(pts)
        z = standardize_tokens(x[:, 1:] + pos[:, 1:]).reshape(-1, model.trans_dim).double()
        n_b = z.shape[0]
        mean_b = z.mean(0)
        m2_b = ((z - mean_b) ** 2).sum(0)
        delta = mean_b - mean
        total = count + n_b
        mean = mean + delta * (n_b / total)
        m2 = m2 + m2_b + delta**2 * (count * n_b / total)
        count = total
    std = (m2 / (count - 1)).sqrt()
    return mean.float(), std.float()


def source_statistics(model: PointTransformer, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if CACHE.exists():
        cached = np.load(CACHE)
        return torch.from_numpy(cached["mean"]).to(device), torch.from_numpy(cached["std"]).to(device)
    mean, std = compute_source_statistics(model, device)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".tmp.npz")
    np.savez(tmp, mean=mean.cpu().numpy(), std=std.cpu().numpy())
    tmp.replace(CACHE)
    return mean, std
