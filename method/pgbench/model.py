from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def fps(points: torch.Tensor, groups: int) -> torch.Tensor:
    """Furthest-point sampling for small point clouds."""
    bsz, npts, _ = points.shape
    centroids = torch.zeros(bsz, groups, dtype=torch.long, device=points.device)
    distance = torch.full((bsz, npts), 1e10, device=points.device)
    farthest = torch.zeros(bsz, dtype=torch.long, device=points.device)
    batch = torch.arange(bsz, device=points.device)
    for i in range(groups):
        centroids[:, i] = farthest
        centroid = points[batch, farthest].view(bsz, 1, 3)
        dist = ((points - centroid) ** 2).sum(-1)
        distance = torch.minimum(distance, dist)
        farthest = distance.max(-1).indices
    return points[batch[:, None], centroids]


def group_points(points: torch.Tensor, num_group: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    centers = fps(points, num_group)
    dist = torch.cdist(centers, points)
    idx = dist.topk(k=group_size, dim=-1, largest=False).indices
    bsz = points.shape[0]
    batch = torch.arange(bsz, device=points.device).view(bsz, 1, 1)
    neighborhoods = points[batch, idx]
    neighborhoods = neighborhoods - centers.unsqueeze(2)
    return neighborhoods, centers


class TokenEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Linear(64, dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, neighborhoods: torch.Tensor) -> torch.Tensor:
        bsz, groups, size, _ = neighborhoods.shape
        x = neighborhoods.reshape(bsz * groups * size, 3)
        x = self.net(x).reshape(bsz, groups, size, -1)
        return x.max(dim=2).values


class PurgeBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        y = self.norm1(tokens)
        attn, _ = self.attn(y, y, y, need_weights=False)
        tokens = tokens + attn
        return tokens + self.mlp(self.norm2(tokens))


class PointPurgeTransformer(nn.Module):
    def __init__(
        self,
        num_classes: int = 4,
        dim: int = 96,
        depth: int = 4,
        heads: int = 4,
        num_group: int = 32,
        group_size: int = 16,
    ):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.dim = dim
        self.encoder = TokenEncoder(dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([PurgeBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Sequential(
            nn.Linear(dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.cls_pos, std=0.02)

    def embed(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        neighborhoods, centers = group_points(points, self.num_group, self.group_size)
        token = self.encoder(neighborhoods)
        cls = self.cls.expand(points.shape[0], -1, -1)
        pos = torch.cat([self.cls_pos.expand(points.shape[0], -1, -1), self.pos(centers)], dim=1)
        return torch.cat([cls, token], dim=1), pos

    @staticmethod
    def _standardize_tokens(x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=-1, keepdim=True)
        return x / (x.std(dim=-1, keepdim=True) + 1e-6)

    def source_statistics(self, loader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        count = torch.zeros(len(self.blocks), device=device)
        mean = torch.zeros(len(self.blocks), self.dim, device=device)
        m2 = torch.zeros_like(mean)
        self.eval()
        with torch.no_grad():
            for points, _ in loader:
                x, pos = self.embed(points.to(device))
                for layer, block in enumerate(self.blocks):
                    z = self._standardize_tokens((x + pos)[:, 1:]).reshape(-1, self.dim)
                    for row in z:
                        count[layer] += 1
                        delta = row - mean[layer]
                        mean[layer] += delta / count[layer]
                        m2[layer] += delta * (row - mean[layer])
                    x = block(x + pos)
        denom = (count - 1).clamp_min(1).view(-1, 1)
        std = torch.sqrt(m2 / denom).clamp_min(1e-3)
        return mean.detach(), std.detach()

    def _prototype_purge(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        source_stats: tuple[torch.Tensor, torch.Tensor],
        purge_size: int,
        layer: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if purge_size <= 0:
            return x, pos
        mean, std = source_stats
        token = self._standardize_tokens((x + pos)[:, 1:])
        dist = (((token - mean[layer][None, None, :]) / std[layer][None, None, :]) ** 2).sum(-1).sqrt()
        keep = dist.argsort(dim=-1)[:, : x.shape[1] - 1 - purge_size].sort(dim=-1).values
        keep = keep.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return torch.cat([x[:, :1], torch.gather(x[:, 1:], 1, keep)], dim=1), torch.cat(
            [pos[:, :1], torch.gather(pos[:, 1:], 1, keep)], dim=1
        )

    def _cls_purge(self, x: torch.Tensor, pos: torch.Tensor, purge_size: int, block: PurgeBlock) -> tuple[torch.Tensor, torch.Tensor]:
        if purge_size <= 0:
            return x, pos
        normed = block.norm1(x + pos)
        dim = normed.shape[-1]
        q = F.linear(
            normed[:, :1],
            block.attn.in_proj_weight[:dim],
            block.attn.in_proj_bias[:dim] if block.attn.in_proj_bias is not None else None,
        )
        k = F.linear(
            normed[:, 1:],
            block.attn.in_proj_weight[dim : 2 * dim],
            block.attn.in_proj_bias[dim : 2 * dim] if block.attn.in_proj_bias is not None else None,
        )
        dist = -F.cosine_similarity(q, k, dim=-1)
        keep = dist.argsort(dim=-1)[:, : x.shape[1] - 1 - purge_size].sort(dim=-1).values
        keep = keep.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        return torch.cat([x[:, :1], torch.gather(x[:, 1:], 1, keep)], dim=1), torch.cat(
            [pos[:, :1], torch.gather(pos[:, 1:], 1, keep)], dim=1
        )

    def forward(
        self,
        points: torch.Tensor,
        method: str = "source_only",
        purge_size: int = 0,
        source_stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        x, pos = self.embed(points)
        for layer, block in enumerate(self.blocks):
            if layer == 0 and method == "pg_sp":
                if source_stats is None:
                    raise ValueError("pg_sp requires source_stats")
                x, pos = self._prototype_purge(x, pos, source_stats, purge_size, layer)
            elif layer == 0 and method == "pg_sf":
                x, pos = self._cls_purge(x, pos, purge_size, block)
            x = block(x + pos)
        x = self.norm(x)
        feat = torch.cat([x[:, 0], x[:, 1:].max(dim=1).values], dim=-1)
        return self.head(feat)


def reset_batchnorm(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, nn.modules.batchnorm._BatchNorm):
            child.running_mean = None
            child.running_var = None
