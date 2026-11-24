"""Command-line entry point used by method/pg_sp/predict.sh and method/pg_sf/predict.sh.

Reads the evaluator's target stream (``num_batches`` and ``points_00000`` ... arrays; each
array is one target batch of clouds from a single target domain), adapts to every batch
independently with Purge-Gate, and writes ``logits`` (one row per cloud, stream order).
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from data.backbone import DEFAULT_CHECKPOINT, load_source_model, reset_batchnorm_statistics
from method.purge_gate.pg import PAPER_PURGE_SIZES, purge_gate_logits
from method.purge_gate.source_stats import resample, source_statistics


def iter_batches(path: str):
    data = np.load(path)
    for k in range(int(data["num_batches"])):
        yield data[f"points_{k:05d}"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["pg_sp", "pg_sf"], required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--purge-sizes", default=",".join(str(s) for s in PAPER_PURGE_SIZES))
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    purge_sizes = [int(s) for s in args.purge_sizes.split(",")]

    model = load_source_model(DEFAULT_CHECKPOINT, device)
    stats = source_statistics(model, device) if args.variant == "pg_sp" else None
    reset_batchnorm_statistics(model)  # BN uses each target batch's own statistics (paper Sec. 3.3.2)

    outputs = []
    with torch.no_grad():
        for points in iter_batches(args.input):
            pts = resample(torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).to(device))
            logits = purge_gate_logits(model, pts, args.variant, purge_sizes, stats)
            outputs.append(logits.float().cpu().numpy())
    np.savez(args.output, logits=np.concatenate(outputs, axis=0))


if __name__ == "__main__":
    main()
