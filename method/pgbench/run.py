from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.synthetic_pg import CORRUPTIONS, ProceduralPointClouds, SyntheticConfig
from method.pgbench.model import PointPurgeTransformer, reset_batchnorm


def entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    return float((logits.argmax(-1) == labels).float().mean().item() * 100.0)


def train(args: argparse.Namespace, device: torch.device) -> Path:
    torch.manual_seed(args.seed)
    cfg = SyntheticConfig(seed=args.seed)
    loader = DataLoader(ProceduralPointClouds("train", "clean", cfg), batch_size=args.batch_size, shuffle=True)
    model = PointPurgeTransformer(num_classes=cfg.num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    for _ in range(args.epochs):
        model.train()
        for points, labels in loader:
            points, labels = points.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(points), labels)
            loss.backward()
            opt.step()
    ckpt = Path(args.checkpoint)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "seed": args.seed}, ckpt)
    return ckpt


@torch.no_grad()
def evaluate(args: argparse.Namespace, device: torch.device) -> dict:
    cfg = SyntheticConfig(seed=args.seed)
    model = PointPurgeTransformer(num_classes=cfg.num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    train_loader = DataLoader(ProceduralPointClouds("train", "clean", cfg), batch_size=args.batch_size, shuffle=False)
    source_stats = model.source_statistics(train_loader, device)
    purge_sizes = [int(x) for x in args.purge_sizes.split(",")]

    out = {
        "metadata": {
            "checkpoint": args.checkpoint,
            "purge_sizes": purge_sizes,
            "synthetic_benchmark_version": "nontrivial_core_v3",
            "algorithm": "Purge-Gate with source-prototype and source-free token purging",
            "uses_backprop_at_test": {
                "source_only": 0.0,
                "pg_sp": 0.0,
                "pg_sf": 0.0,
            },
        },
        "experiments": {},
    }
    for corruption in CORRUPTIONS:
        if corruption == "clean" and not args.include_clean:
            continue
        loader = DataLoader(ProceduralPointClouds("test", corruption, cfg), batch_size=args.batch_size, shuffle=False)
        labels_all, source_logits, pgsp_logits, pgsf_logits = [], [], [], []
        for points, labels in loader:
            points, labels = points.to(device), labels.to(device)
            labels_all.append(labels.cpu())
            reset_batchnorm(model)
            source_logits.append(model(points, method="source_only").cpu())

            sp_candidates, sf_candidates = [], []
            for purge_size in purge_sizes:
                reset_batchnorm(model)
                sp_candidates.append(model(points, method="pg_sp", purge_size=purge_size, source_stats=source_stats).unsqueeze(1))
                reset_batchnorm(model)
                sf_candidates.append(model(points, method="pg_sf", purge_size=purge_size).unsqueeze(1))
            sp = torch.cat(sp_candidates, dim=1)
            sf = torch.cat(sf_candidates, dim=1)
            sp_pick = entropy(sp).argmin(dim=1)
            sf_pick = entropy(sf).argmin(dim=1)
            pgsp_logits.append(sp[torch.arange(sp.shape[0], device=device), sp_pick].cpu())
            pgsf_logits.append(sf[torch.arange(sf.shape[0], device=device), sf_pick].cpu())

        labels = torch.cat(labels_all)
        src = torch.cat(source_logits)
        sp = torch.cat(pgsp_logits)
        sf = torch.cat(pgsf_logits)
        out["experiments"][f"synthetic_{corruption}"] = {
            "labels": labels.tolist(),
            "predictions": {
                "source_only": src.argmax(-1).tolist(),
                "pg_sp": sp.argmax(-1).tolist(),
                "pg_sf": sf.argmax(-1).tolist(),
            },
            "logits": {
                "source_only": src.tolist(),
                "pg_sp": sp.tolist(),
                "pg_sf": sf.tolist(),
            },
            "summary": {
                "source_only_acc": accuracy(src, labels),
                "pg_sp_acc": accuracy(sp, labels),
                "pg_sf_acc": accuracy(sf, labels),
            },
        }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "evaluate", "reproduce"], default="reproduce")
    parser.add_argument("--checkpoint", default="checkpoints/pgbench.pt")
    parser.add_argument("--output", default="outputs/pgbench_predictions.json")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--purge-sizes", default="0,2,4,8,12,16")
    parser.add_argument("--include-clean", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode in {"train", "reproduce"}:
        train(args, device)
    if args.mode in {"evaluate", "reproduce"}:
        result = evaluate(args, device)
        print(json.dumps({k: v["summary"] for k, v in result["experiments"].items()}, indent=2))


if __name__ == "__main__":
    main()
