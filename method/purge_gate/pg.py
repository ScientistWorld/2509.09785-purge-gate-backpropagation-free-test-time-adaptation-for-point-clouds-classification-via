"""Purge-Gate (PG): backpropagation-free token purging before attention (paper Sec. 3.2-3.3).

For each target batch:
  1. BatchNorm layers use the current batch's statistics (Sec. 3.3.2, "BN reset").
  2. Tokens are built once (FPS centres + kNN groups -> token embedding E(.) + positions).
  3. For every purge size L in the candidate set, the L most divergent non-CLS tokens are
     removed at the input of the first attention layer (eq. 11) and the rest of the network
     is run on the purified sequence.
       * PG-SP: divergence = diagonal Mahalanobis distance of the standardised token
         (E(x)+pos) to source statistics (mu_S, sigma_S) accumulated with Welford (eq. 12-15).
       * PG-SF: divergence = negative cosine similarity between the CLS query
         G = LN([cls]) W_Q and each token key LN(x_t) W_K of the first block (eq. 18-19).
  4. Per sample, the logits with minimum softmax entropy over the candidate set are kept (eq. 20-21).
No parameter is updated and no gradient is computed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from data.backbone import PointTransformer

PAPER_PURGE_SIZES = (0, 2, 4, 8, 16, 32)


def softmax_entropy(logits: torch.Tensor) -> torch.Tensor:
    return -(logits.softmax(-1) * logits.log_softmax(-1)).sum(-1)


def standardize_tokens(z: torch.Tensor) -> torch.Tensor:
    """Per-token zero mean / unit variance across channels (as the first LayerNorm sees it)."""
    z = z - z.mean(dim=-1, keepdim=True)
    return z / (z.std(dim=-1, keepdim=True) + 1e-6)


def sp_divergence(x: torch.Tensor, pos: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """PG-SP token divergence (B, G): Mahalanobis distance with diagonal source covariance (eq. 15)."""
    z = standardize_tokens(x[:, 1:] + pos[:, 1:])
    return (((z - mean) / std) ** 2).sum(-1).sqrt()


def sf_divergence(model: PointTransformer, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """PG-SF token divergence (B, G): -cos(LN([cls]) W_Q, LN(x_t) W_K) in the first block (eq. 18-19)."""
    block = model.blocks.blocks[0]
    dim = x.shape[-1]
    w = block.attn.qkv.weight
    q_cls = F.linear(block.norm1(x[:, :1] + pos[:, :1]), w[:dim])
    k_tok = F.linear(block.norm1(x[:, 1:] + pos[:, 1:]), w[dim : 2 * dim])
    return -F.cosine_similarity(q_cls, k_tok, dim=-1)


def purge(x: torch.Tensor, pos: torch.Tensor, divergence: torch.Tensor, purge_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove the `purge_size` most divergent non-CLS tokens (eq. 11); keeps token order."""
    if purge_size <= 0:
        return x, pos
    n_keep = x.shape[1] - 1 - purge_size
    keep = divergence.argsort(dim=-1)[:, :n_keep].sort(dim=-1).values
    keep = keep.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    x = torch.cat([x[:, :1], torch.gather(x[:, 1:], 1, keep)], dim=1)
    pos = torch.cat([pos[:, :1], torch.gather(pos[:, 1:], 1, keep)], dim=1)
    return x, pos


@torch.no_grad()
def purge_gate_logits(
    model: PointTransformer,
    points: torch.Tensor,
    variant: str,
    purge_sizes=PAPER_PURGE_SIZES,
    source_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_candidates: bool = False,
):
    """Purge-Gate prediction for one target batch. Assumes BN statistics were reset on `model`."""
    x, pos = model.embed(points)
    if variant == "pg_sp":
        if source_stats is None:
            raise ValueError("pg_sp needs source statistics")
        divergence = sp_divergence(x, pos, source_stats[0], source_stats[1])
    elif variant == "pg_sf":
        divergence = sf_divergence(model, x, pos)
    else:
        raise ValueError(f"unknown Purge-Gate variant {variant!r}")
    candidates = []
    for size in purge_sizes:
        xs, ps = purge(x, pos, divergence, int(size))
        candidates.append(model.forward_tokens(xs, ps))
    candidates = torch.stack(candidates, dim=1)  # (B, K, classes)
    pick = softmax_entropy(candidates).argmin(dim=1)
    logits = candidates[torch.arange(candidates.shape[0], device=candidates.device), pick]
    if return_candidates:
        return logits, candidates
    return logits
