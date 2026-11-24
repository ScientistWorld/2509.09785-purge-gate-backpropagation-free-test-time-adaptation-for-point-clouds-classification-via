"""One-off generator of the dev / hidden-test split of the ModelNet40-C target shapes (stdlib only).

The 2468 ModelNet40 test shapes (the shapes every ModelNet40-C corruption is built on) are
split per class 50/50 with a fixed seed:

* ``eval/train/dev_split.json``  - dev half: shape indices + labels (visible to methods' authors).
* ``eval/test/test_split.json``  - hidden half: shape indices + pinned input checksums.
* ``eval/test/test_labels.json`` - hidden half labels (read by the hidden test only).

Run once with the ModelNet40-C archive; the outputs are committed. Re-running reproduces them.

    python3 -I eval/test/make_splits.py data/downloads/raw/modelnet40_c.zip
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLIT_SEED = 20250915
SETS = [
    "clean", "uniform", "gaussian", "impulse", "upsampling", "background",
    "occlusion", "lidar", "density_inc", "density", "cutout",
    "rotation", "shear", "distortion", "distortion_rbf", "distortion_rbf_inv",
]


def _labels(archive: Path) -> list[int]:
    raw = zipfile.ZipFile(archive).read("modelnet40_c/label.npy")
    assert raw[:6] == b"\x93NUMPY" and raw[6] == 1
    hlen = struct.unpack("<H", raw[8:10])[0]
    header = ast.literal_eval(raw[10 : 10 + hlen].decode("latin1"))
    assert header["descr"] == "|u1" and header["shape"] == (2468, 1)
    return list(raw[10 + hlen : 10 + hlen + 2468])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    labels = _labels(Path(sys.argv[1]))
    rng = random.Random(SPLIT_SEED)
    test_idx, dev_idx = [], []
    for c in range(40):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        half = len(idx) // 2
        test_idx += idx[:half]
        dev_idx += idx[half:]
    test_idx.sort()
    dev_idx.sort()
    inputs = ROOT / "data" / "downloads" / "modelnet40_c"
    checksums = {name: _sha256(inputs / f"{name}.npy") for name in SETS}
    ckpt = _sha256(ROOT / "data" / "downloads" / "point_mae" / "modelnet_1k.pth")

    (ROOT / "eval" / "train" / "dev_split.json").write_text(
        json.dumps({"indices": dev_idx, "labels": [labels[i] for i in dev_idx],
                    "input_sha256": checksums, "checkpoint_sha256": ckpt}, indent=1)
    )
    (ROOT / "eval" / "test" / "test_split.json").write_text(
        json.dumps({"indices": test_idx, "input_sha256": checksums, "checkpoint_sha256": ckpt}, indent=1)
    )
    (ROOT / "eval" / "test" / "test_labels.json").write_text(json.dumps({"labels": [labels[i] for i in test_idx]}))
    print(f"dev {len(dev_idx)} shapes, hidden test {len(test_idx)} shapes")


if __name__ == "__main__":
    main()
