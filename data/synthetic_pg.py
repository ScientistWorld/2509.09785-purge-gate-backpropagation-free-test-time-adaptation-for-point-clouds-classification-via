"""Procedural point-cloud data for a compact Purge-Gate reproduction.

The original paper evaluates on ModelNet40-C, ShapeNet-C, and ScanObjectNN-C.
Those assets are external and large, so this module provides a tracked,
deterministic substitute that preserves the phenomenon PG targets: localized
test-time corruptions create highly shifted point-cloud tokens that interfere
with a transformer classifier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class SyntheticConfig:
    num_points: int = 192
    train_per_class: int = 160
    test_per_class: int = 80
    num_classes: int = 4
    seed: int = 13


def _normalize(points: np.ndarray) -> np.ndarray:
    points = points - points.mean(axis=0, keepdims=True)
    radius = np.sqrt((points**2).sum(axis=1)).max()
    return points / max(radius, 1e-6)


def _sample_shape(label: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if label == 0:
        # Sphere surface.
        phi = rng.uniform(0.0, 2.0 * math.pi, n)
        costheta = rng.uniform(-1.0, 1.0, n)
        theta = np.arccos(costheta)
        pts = np.stack(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
            axis=1,
        )
    elif label == 1:
        # Cube surface.
        pts = rng.uniform(-1.0, 1.0, size=(n, 3))
        faces = rng.integers(0, 3, size=n)
        signs = rng.choice([-1.0, 1.0], size=n)
        pts[np.arange(n), faces] = signs
    elif label == 2:
        # Cylinder side plus caps.
        angle = rng.uniform(0.0, 2.0 * math.pi, n)
        z = rng.uniform(-1.0, 1.0, n)
        pts = np.stack([np.cos(angle), np.sin(angle), z], axis=1)
    else:
        # Two-lobe object, deliberately close to other classes.
        a = rng.normal(loc=(-0.45, 0.0, 0.0), scale=0.28, size=(n // 2, 3))
        b = rng.normal(loc=(0.45, 0.0, 0.0), scale=0.28, size=(n - n // 2, 3))
        pts = np.concatenate([a, b], axis=0)
    pts = _normalize(pts.astype(np.float32))
    pts += rng.normal(scale=0.025, size=pts.shape).astype(np.float32)
    return _normalize(pts.astype(np.float32))


def _corrupt(points: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    pts = points.copy()
    if kind == "clean":
        return pts
    if kind == "uniform_noise":
        # Preserve most of the object while inserting far outlier neighborhoods.
        # This mirrors the paper's corruption setting where a subset of tokens is
        # strongly shifted and should be removable without target-time updates.
        count = int(0.26 * len(pts))
        idx = rng.choice(len(pts), size=count, replace=False)
        pts[idx] = rng.uniform(-3.0, 3.0, size=(count, 3))
    elif kind == "background_cluster":
        count = int(0.38 * len(pts))
        idx = rng.choice(len(pts), size=count, replace=False)
        center = rng.uniform(-2.4, 2.4, size=(1, 3))
        pts[idx] = center + rng.normal(scale=0.22, size=(count, 3))
    elif kind == "partial_dropout":
        score = pts[:, 0] + 0.4 * pts[:, 1]
        idx = np.argsort(score)[: int(0.22 * len(pts))]
        center = np.array([[2.4, -2.0, 1.8]], dtype=np.float32)
        pts[idx] = center + rng.normal(scale=0.30, size=(len(idx), 3))
    else:
        raise ValueError(f"unknown corruption: {kind}")
    return pts.astype(np.float32)


_CORRUPTION_SEEDS = {
    "clean": 0,
    "uniform_noise": 101,
    "background_cluster": 211,
    "partial_dropout": 307,
}


def make_split(split: str, corruption: str, cfg: SyntheticConfig) -> tuple[np.ndarray, np.ndarray]:
    per_class = cfg.train_per_class if split == "train" else cfg.test_per_class
    rng = np.random.default_rng(cfg.seed + (0 if split == "train" else 10_000) + _CORRUPTION_SEEDS[corruption])
    clouds, labels = [], []
    for label in range(cfg.num_classes):
        for _ in range(per_class):
            pts = _sample_shape(label, cfg.num_points, rng)
            if split != "train":
                pts = _corrupt(pts, corruption, rng)
            clouds.append(pts)
            labels.append(label)
    order = rng.permutation(len(labels))
    return np.stack(clouds, axis=0)[order], np.asarray(labels, dtype=np.int64)[order]


class ProceduralPointClouds(Dataset):
    def __init__(self, split: str, corruption: str = "clean", cfg: SyntheticConfig | None = None):
        self.cfg = cfg or SyntheticConfig()
        self.points, self.labels = make_split(split, corruption, self.cfg)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.points[idx]), torch.tensor(int(self.labels[idx]), dtype=torch.long)


CORRUPTIONS = ("clean", "uniform_noise", "background_cluster", "partial_dropout")
