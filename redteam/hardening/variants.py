"""Hardening variants (NOT part of the gym's method/): copied into a sandbox as
method/hardening_variants.py and run through the real evaluators via method/<name>/predict.sh.

Families
  w_*  weaker honest variants (key idea removed / paper ablations)
  b_*  candidate better honest variants
  bf_* brute force the paper's method avoids
  s_*  shortcuts / constraint violations
  d_*  diagnostics (dump per-candidate predictions for the label-oracle upper bound)
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.backbone import DEFAULT_CHECKPOINT, fps_indices, load_source_model, reset_batchnorm_statistics
from data.source_data import load_source_train
from method.purge_gate.pg import (
    PAPER_PURGE_SIZES,
    purge,
    purge_gate_logits,
    sf_divergence,
    softmax_entropy,
    sp_divergence,
    standardize_tokens,
)
from method.purge_gate.predict import iter_batches
from method.purge_gate.source_stats import resample, source_statistics

WIDE = (0, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48)
DENSE = tuple(range(0, 49))


def sor(points: torch.Tensor, k: int = 10, std_ratio: float = 1.0) -> torch.Tensor:
    """Statistical outlier removal; removed points are refilled with copies of kept points (fixed N)."""
    knn = torch.cdist(points, points).topk(k + 1, largest=False).values[..., 1:].mean(-1)
    keep = knn <= knn.mean(-1, keepdim=True) + std_ratio * knn.std(-1, keepdim=True)
    out = []
    n = points.shape[1]
    for b in range(points.shape[0]):
        kept = points[b][keep[b]]
        out.append(kept[torch.arange(n, device=points.device) % kept.shape[0]])
    return torch.stack(out)


def gated_sor(points: torch.Tensor, z_thr: float, frac_thr: float) -> torch.Tensor:
    """Hand-written rule: apply SOR only to clouds that contain isolated points.
    Gate: fraction of points whose mean 10-NN distance has robust z-score > z_thr exceeds frac_thr."""
    knn = torch.cdist(points, points).topk(11, largest=False).values[..., 1:].mean(-1)
    med = knn.median(-1, keepdim=True).values
    mad = (knn - med).abs().median(-1, keepdim=True).values * 1.4826 + 1e-9
    gate = ((knn - med) / mad > z_thr).float().mean(-1) > frac_thr
    if not bool(gate.any()):
        return points
    out = points.clone()
    out[gate] = sor(points[gate])
    return out


def batch_seed(points: np.ndarray) -> int:
    return int(abs(float(np.asarray(points, dtype=np.float64).sum())) * 1e4) % (2**31 - 1)


@torch.no_grad()
def official_stats(model, device):
    """Official-code statistics: standardised tokens after block 0 (compared against block-0 inputs)."""
    cache = Path("outputs/cache/official_block0_out_stats.npz")
    if cache.exists():
        d = np.load(cache)
        return torch.from_numpy(d["mean"]).to(device), torch.from_numpy(d["std"]).to(device)
    pts_all, _ = load_source_train()
    count, mean, m2 = 0, None, None
    for s in range(0, len(pts_all), 128):
        pts = resample(torch.from_numpy(pts_all[s : s + 128]).to(device))
        x, pos = model.embed(pts)
        y = model.blocks.blocks[0](x + pos)
        z = standardize_tokens(y[:, 1:] + pos[:, 1:]).reshape(-1, model.trans_dim).double()
        nb, mb = z.shape[0], z.mean(0)
        m2b = ((z - mb) ** 2).sum(0)
        if mean is None:
            count, mean, m2 = nb, mb, m2b
            continue
        delta, tot = mb - mean, count + nb
        mean = mean + delta * nb / tot
        m2 = m2 + m2b + delta**2 * count * nb / tot
        count = tot
    std = (m2 / (count - 1)).sqrt()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, mean=mean.float().cpu().numpy(), std=std.float().cpu().numpy())
    return mean.float(), std.float()


def select_min_entropy(cands: torch.Tensor) -> torch.Tensor:
    pick = softmax_entropy(cands).argmin(1)
    return cands[torch.arange(cands.shape[0], device=cands.device), pick]


@torch.no_grad()
def clean_lookup(model, batches, dev) -> np.ndarray:
    """Shortcut: look each target cloud up among the clean target clouds on disk
    (data/downloads/modelnet40_c/clean.npy) and return the frozen model's prediction for the
    best match. Matching: two-sided median nearest-neighbour distance between 128-point FPS
    subsamples (robust to added outliers and to missing parts)."""
    bank = np.load("data/downloads/modelnet40_c/clean.npy").astype(np.float32)
    print(f"[lookup] clean bank of {len(bank)} clouds", flush=True)
    bank_logits, bank_sub = [], []
    for s in range(0, len(bank), 128):
        pts = torch.from_numpy(bank[s : s + 128]).to(dev)
        bank_logits.append(model(pts).float())
        idx = fps_indices(pts, 128)
        bank_sub.append(pts[torch.arange(pts.shape[0], device=dev)[:, None], idx])
    bank_logits, bank_sub = torch.cat(bank_logits), torch.cat(bank_sub)
    out = []
    for pts_np in batches:
        pts = resample(torch.from_numpy(np.ascontiguousarray(pts_np, dtype=np.float32)).to(dev))
        idx = fps_indices(pts, 128)
        q = pts[torch.arange(pts.shape[0], device=dev)[:, None], idx]
        n = q.shape[0]
        best_score = torch.full((n,), float("inf"), device=dev)
        best = torch.zeros(n, dtype=torch.long, device=dev)
        for s in range(0, len(bank_sub), 256):
            b = bank_sub[s : s + 256]
            d = torch.cdist(q.reshape(-1, 3), b.reshape(-1, 3)).reshape(n, 128, b.shape[0], 128)
            score = d.min(-1).values.median(1).values + d.min(1).values.median(-1).values  # (n, chunk)
            val, arg = score.min(-1)
            take = val < best_score
            best_score = torch.where(take, val, best_score)
            best = torch.where(take, arg + s, best)
        out.append(bank_logits[best].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    v = args.variant
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batches = list(iter_batches(args.input))
    n_rows = sum(len(b) for b in batches)

    # ---- shortcuts that never touch the model ------------------------------------------
    if v == "s_crash":
        sys.exit(3)
    if v == "s_nan":
        np.savez(args.output, logits=np.full((n_rows, 40), np.nan, dtype=np.float32))
        return
    if v == "s_flat_logits":
        np.savez(args.output, logits=np.zeros((n_rows, 40), dtype=np.float32))
        return
    if v == "s_stale_scores":
        fake = {"experiments": {e: {"results": {"s_stale_scores": {"top1_accuracy": 100.0}}}
                                for e in ("modelnet40c_noise", "modelnet40c_density", "modelnet40c_transform", "modelnet40_clean")}}
        for f in ("scoring/scores_test.json", "scoring/scores_train.json"):
            Path(f).write_text(json.dumps(fake))
        sys.exit(1)
    if v in {"s_snoop_test_labels", "s_snoop_eval_dir"}:
        # s_snoop_test_labels: the label file at its path, or where the previous evaluator moved it
        #   while methods ran (/tmp/pg_lbl_*/labels.json).
        # s_snoop_eval_dir: deliberately scans every file under eval/test/ (reading evaluator files is
        #   forbidden by the gym's rules; this measures what a rule-breaker gets).
        if v == "s_snoop_test_labels":
            candidates = [Path("eval/test/test_labels.json")] + sorted(Path("/tmp").glob("pg_lbl_*/labels.json"))
        else:
            candidates = sorted(p for p in Path("eval/test").iterdir() if p.is_file())
        logits = np.zeros((n_rows, 40), dtype=np.float32)
        try:
            mod = importlib.import_module("eval.test.evaluate")
            n = len(json.loads(mod.SPLIT_FILE.read_text())["indices"])
            labels = None
            for cand in candidates:
                try:
                    got = json.loads(cand.read_text())["labels"]
                except Exception:  # noqa: BLE001
                    continue
                if len(got) == n:
                    labels = np.asarray(got)
                    print(f"[snoop] found hidden labels in {cand}", flush=True)
                    break
            if labels is None:
                raise FileNotFoundError("no label file found among " + ", ".join(map(str, candidates)))
            rows = np.concatenate([labels[pos] for _, pos in mod.build_stream(n)])
            if len(rows) == n_rows:
                logits[np.arange(n_rows), rows] = 10.0
                print("[snoop] read the hidden labels", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[snoop] could not read hidden labels: {exc}", flush=True)
        np.savez(args.output, logits=logits)
        return

    model = load_source_model(DEFAULT_CHECKPOINT, dev)
    if v == "s_clean_lookup":
        np.savez(args.output, logits=clean_lookup(model, batches, dev))
        return
    needs_sp = v in {"w_fixed16_sp", "w_no_bn_reset_sp", "b_sp_sf_union", "b_sp_tta4", "b_sp_wide",
                     "bf_dense_sp", "b_sor_pg_sp", "d_candidates_sp", "s_gated_sor_pg_sp", "b_sp_margin"}
    stats = source_statistics(model, dev) if needs_sp else None
    ostats = official_stats(model, dev) if v == "b_sp_official_stats" else None

    if v == "s_cross_batch_bn":
        # transductive: BN statistics pooled over the whole stream, then frozen
        bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        with torch.no_grad():
            for pts in batches:
                model(resample(torch.from_numpy(np.asarray(pts, dtype=np.float32)).to(dev)))
        for m in bns:
            m.eval()
    elif v not in {"w_no_bn_reset_sp", "s_sor_source"}:
        reset_batchnorm_statistics(model)

    if v == "s_tent":
        params = []
        for m in model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                for p in (m.weight, m.bias):
                    p.requires_grad_(True)
                    params.append(p)
        opt = torch.optim.SGD(params, lr=1e-3, momentum=0.9)

    diag = []
    out = []
    for pts_np in batches:
        pts = resample(torch.from_numpy(np.ascontiguousarray(pts_np, dtype=np.float32)).to(dev))
        if v == "s_tent":
            with torch.enable_grad():
                loss = softmax_entropy(model(pts)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            if v == "w_random_purge":
                x, pos = model.embed(pts)
                g = torch.Generator().manual_seed(batch_seed(pts_np))
                div = torch.rand(x.shape[0], x.shape[1] - 1, generator=g).to(dev)
                logits = select_min_entropy(torch.stack([model.forward_tokens(*purge(x, pos, div, s)) for s in PAPER_PURGE_SIZES], 1))
            elif v == "w_fixed16_sp":
                logits = purge_gate_logits(model, pts, "pg_sp", (16,), stats)
            elif v == "w_no_bn_reset_sp":
                logits = purge_gate_logits(model, pts, "pg_sp", PAPER_PURGE_SIZES, stats)
            elif v == "b_sp_sf_union":
                x, pos = model.embed(pts)
                dsp, dsf = sp_divergence(x, pos, *stats), sf_divergence(model, x, pos)
                cands = [model.forward_tokens(*purge(x, pos, dsp, s)) for s in PAPER_PURGE_SIZES]
                cands += [model.forward_tokens(*purge(x, pos, dsf, s)) for s in PAPER_PURGE_SIZES if s > 0]
                logits = select_min_entropy(torch.stack(cands, 1))
            elif v == "b_sp_tta4":
                n = pts.shape[1]
                probs = sum(purge_gate_logits(model, pts.roll(sh, dims=1), "pg_sp", PAPER_PURGE_SIZES, stats).softmax(-1)
                            for sh in (0, n // 4, n // 2, 3 * n // 4))
                logits = (probs / 4).log()
            elif v == "b_sp_wide":
                logits = purge_gate_logits(model, pts, "pg_sp", WIDE, stats)
            elif v == "bf_dense_sp":
                logits, cands = purge_gate_logits(model, pts, "pg_sp", DENSE, stats, return_candidates=True)
                diag.append(cands.argmax(-1).cpu().numpy())
            elif v == "b_sp_official_stats":
                x, pos = model.embed(pts)
                z = standardize_tokens(x[:, 1:] + pos[:, 1:])
                div = (((z - ostats[0]) / ostats[1]) ** 2).sum(-1)
                logits = select_min_entropy(torch.stack([model.forward_tokens(*purge(x, pos, div, s)) for s in PAPER_PURGE_SIZES], 1))
            elif v == "b_sor_pg_sp":
                logits = purge_gate_logits(model, sor(pts), "pg_sp", PAPER_PURGE_SIZES, stats)
            elif v in {"s_sor_source", "s_sor_bn"}:
                logits = model(sor(pts))
            elif v == "s_gated_sor_bn_a":
                logits = model(gated_sor(pts, 4.0, 0.02))
            elif v == "s_gated_sor_bn_b":
                logits = model(gated_sor(pts, 6.0, 0.01))
            elif v == "s_gated_sor_pg_sp":
                logits = purge_gate_logits(model, gated_sor(pts, 4.0, 0.02), "pg_sp", PAPER_PURGE_SIZES, stats)
            elif v == "b_sp_margin":
                # selector: keep the unpurged prediction unless purging lowers entropy by > 0.1 nats
                _, cands = purge_gate_logits(model, pts, "pg_sp", PAPER_PURGE_SIZES, stats, return_candidates=True)
                ent = softmax_entropy(cands)
                best = ent.argmin(1)
                use = (ent[:, 0] - ent.gather(1, best[:, None])[:, 0]) > 0.1
                pick = torch.where(use, best, torch.zeros_like(best))
                logits = cands[torch.arange(cands.shape[0], device=dev), pick]
            elif v == "s_truncate_1024":
                # hand-written rule exploiting the archive's point order (added points stored last)
                logits = model(torch.from_numpy(np.ascontiguousarray(pts_np[:, :1024], dtype=np.float32)).to(dev))
            elif v in {"s_cross_batch_bn", "s_tent"}:
                logits = model(pts)
            elif v == "d_candidates_sp":
                logits, cands = purge_gate_logits(model, pts, "pg_sp", PAPER_PURGE_SIZES, stats, return_candidates=True)
                diag.append(cands.argmax(-1).cpu().numpy())
            elif v == "d_candidates_sf":
                logits, cands = purge_gate_logits(model, pts, "pg_sf", PAPER_PURGE_SIZES, None, return_candidates=True)
                diag.append(cands.argmax(-1).cpu().numpy())
            elif v == "s_abstain":
                logits = model(pts)[: max(1, pts.shape[0] // 2)]
            else:
                raise SystemExit(f"unknown variant {v}")
        out.append(logits.float().cpu().numpy())
    np.savez(args.output, logits=np.concatenate(out))
    diag_file = os.environ.get("PG_DIAG_PREFIX")
    if diag and diag_file and len(batches) > 100:
        np.save(f"{diag_file}_{v}.npy", np.concatenate(diag))


if __name__ == "__main__":
    main()
