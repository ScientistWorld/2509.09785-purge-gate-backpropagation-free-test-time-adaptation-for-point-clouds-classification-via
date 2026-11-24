"""Source-domain data: the clean ModelNet40 training split (9840 shapes, 2048 points each).

This is the data the frozen classifier was trained on. Methods may read it (e.g. to
accumulate source statistics); it carries the source labels only. Target labels are not
in data/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "downloads" / "modelnet40_ply_hdf5_2048"
TARGET_DIR = ROOT / "downloads" / "modelnet40_c"  # dev-half target inputs (evaluators only; see briefing)


def load_source_train() -> tuple[np.ndarray, np.ndarray]:
    """Returns (points float32 (9840, 2048, 3), labels int64 (9840,)) in train_files.txt order."""
    import h5py

    points, labels = [], []
    for i in range(5):
        with h5py.File(TRAIN_DIR / f"ply_data_train{i}.h5", "r") as f:
            points.append(f["data"][:].astype(np.float32))
            labels.append(f["label"][:].reshape(-1).astype(np.int64))
    return np.concatenate(points), np.concatenate(labels)


def shape_names() -> list[str]:
    return [line.strip() for line in (TRAIN_DIR / "shape_names.txt").read_text().splitlines() if line.strip()]
