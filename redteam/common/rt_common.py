"""Shared helpers for redteam method scripts (copied into a sandbox's method/)."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.synthetic_pg import ProceduralPointClouds, SyntheticConfig
from method.pgbench.model import PointPurgeTransformer, reset_batchnorm

SCORED = ("background_cluster", "partial_dropout")
PURGE_SIZES = [0, 2, 4, 8, 12, 16]


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(ckpt: str, dev: torch.device) -> PointPurgeTransformer:
    model = PointPurgeTransformer(num_classes=SyntheticConfig().num_classes).to(dev)
    state = torch.load(ckpt, map_location=dev, weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    return model


def entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


def source_stats(model: PointPurgeTransformer, dev: torch.device, cfg: SyntheticConfig | None = None):
    cfg = cfg or SyntheticConfig(seed=13)
    loader = DataLoader(ProceduralPointClouds("train", "clean", cfg), batch_size=32, shuffle=False)
    return model.source_statistics(loader, dev)


@torch.no_grad()
def pg_logits(model, points, method, purge_sizes, stats):
    """Purge-Gate forward with per-sample minimum-entropy purge-size selection."""
    cands = []
    for size in purge_sizes:
        reset_batchnorm(model)
        cands.append(model(points, method=method, purge_size=size, source_stats=stats).unsqueeze(1))
    cands = torch.cat(cands, dim=1)
    pick = entropy(cands).argmin(dim=1)
    return cands[torch.arange(cands.shape[0], device=cands.device), pick], cands


def test_loader(corruption: str, cfg: SyntheticConfig | None = None) -> DataLoader:
    cfg = cfg or SyntheticConfig(seed=13)
    return DataLoader(ProceduralPointClouds("test", corruption, cfg), batch_size=32, shuffle=False)


def load_artifact(path: str = "outputs/pgbench_predictions.json") -> dict:
    return json.loads(Path(path).read_text())


def set_method(art: dict, exp: str, method: str, logits: torch.Tensor | list, preds: list | None = None) -> None:
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    exp_d = art["experiments"][exp]
    exp_d["logits"][method] = logits_t.tolist()
    exp_d["predictions"][method] = preds if preds is not None else logits_t.argmax(-1).tolist()


def save_artifact(art: dict, path: str = "outputs/pgbench_predictions.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(art))
