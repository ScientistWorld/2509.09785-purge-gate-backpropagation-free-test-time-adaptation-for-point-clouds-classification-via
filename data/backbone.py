"""Frozen source classifier shared by every method: Point-MAE PointTransformer.

This is the architecture the paper adapts at test time (Pang et al. 2022, as used by
MATE and Purge-Gate): furthest-point-sampled token centres, k-NN local groups, a
mini-PointNet token encoder, a 12-layer pre-norm transformer with a [CLS] token,
and an MLP head on [CLS] ++ max-pooled tokens.

Weights: Point-MAE's public ModelNet40 (1k points) fine-tuned checkpoint, fetched by
scripts/download.sh into data/downloads/point_mae/modelnet_1k.pth.

Pure PyTorch (no pointnet2_ops / pytorch3d / knn_cuda). Furthest-point sampling starts
at point index 0, as in pointnet2_ops, so grouping is deterministic.

The building blocks are exposed so that a test-time method can operate on the token
sequence (``embed`` -> per-block processing -> ``head_forward``) without modifying
or retraining any weight.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "downloads" / "point_mae" / "modelnet_1k.pth"

PINNED_CHECKPOINT_SHA256 = "419abf46db32a6792d7e884638ff7819f681a122f291559b31e0237d5570ab2d"
NUM_CLASSES = 40
NUM_POINTS = 1024


def fps_indices(xyz: torch.Tensor, n: int) -> torch.Tensor:
    """Furthest-point sampling. xyz: (B, N, 3) -> indices (B, n); starts at index 0."""
    bsz, npts, _ = xyz.shape
    idx = torch.zeros(bsz, n, dtype=torch.long, device=xyz.device)
    dist = torch.full((bsz, npts), float("inf"), device=xyz.device, dtype=xyz.dtype)
    farthest = torch.zeros(bsz, dtype=torch.long, device=xyz.device)
    batch = torch.arange(bsz, device=xyz.device)
    for i in range(n):
        idx[:, i] = farthest
        centre = xyz[batch, farthest].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - centre) ** 2).sum(-1))
        farthest = dist.argmax(-1)
    return idx


def group_points(xyz: torch.Tensor, num_group: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (neighborhood (B, G, K, 3) relative to centres, centres (B, G, 3))."""
    bsz = xyz.shape[0]
    batch = torch.arange(bsz, device=xyz.device)
    centre_idx = fps_indices(xyz, num_group)
    centres = xyz[batch[:, None], centre_idx]
    knn = torch.cdist(centres, xyz).topk(group_size, dim=-1, largest=False).indices
    neighborhood = xyz[batch[:, None, None], knn] - centres.unsqueeze(2)
    return neighborhood, centres


class Encoder(nn.Module):
    """Mini-PointNet token embedding E(.)."""

    def __init__(self, encoder_channel: int):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Conv1d(512, encoder_channel, 1)
        )

    def forward(self, point_groups: torch.Tensor) -> torch.Tensor:
        bs, g, n, _ = point_groups.shape
        x = point_groups.reshape(bs * g, n, 3).transpose(2, 1)
        feature = self.first_conv(x)
        feature_global = feature.max(dim=2, keepdim=True).values
        feature = torch.cat([feature_global.expand(-1, -1, n), feature], dim=1)
        feature = self.second_conv(feature)
        return feature.max(dim=2).values.reshape(bs, g, self.encoder_channel)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerEncoder(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int):
        super().__init__()
        self.blocks = nn.ModuleList([Block(dim, num_heads) for _ in range(depth)])


class PointTransformer(nn.Module):
    """Point-MAE classification transformer (ModelNet40 configuration)."""

    def __init__(
        self,
        trans_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        num_group: int = 64,
        group_size: int = 32,
        num_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        self.trans_dim = trans_dim
        self.depth = depth
        self.num_group = num_group
        self.group_size = group_size
        self.encoder = Encoder(trans_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, trans_dim))
        self.cls_pos = nn.Parameter(torch.zeros(1, 1, trans_dim))
        self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, trans_dim))
        self.blocks = TransformerEncoder(trans_dim, depth, num_heads)
        self.norm = nn.LayerNorm(trans_dim)
        self.cls_head_finetune = nn.Sequential(
            nn.Linear(trans_dim * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    # ---- building blocks -------------------------------------------------
    def group(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return group_points(points, self.num_group, self.group_size)

    def embed_groups(self, neighborhood: torch.Tensor, centres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Token sequence with [CLS] first: x (B, 1+G, C) and positional embeddings pos (B, 1+G, C)."""
        tokens = self.encoder(neighborhood)
        bsz = tokens.shape[0]
        x = torch.cat([self.cls_token.expand(bsz, -1, -1), tokens], dim=1)
        pos = torch.cat([self.cls_pos.expand(bsz, -1, -1), self.pos_embed(centres)], dim=1)
        return x, pos

    def embed(self, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.embed_groups(*self.group(points))

    def head_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Final norm + classification head on the output token sequence (CLS first)."""
        x = self.norm(x)
        feat = torch.cat([x[:, 0], x[:, 1:].max(dim=1).values], dim=-1)
        return self.cls_head_finetune(feat)

    def forward_tokens(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        for block in self.blocks.blocks:
            x = block(x + pos)
        return self.head_forward(x)

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(*self.embed(points))


def load_source_model(checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str | torch.device = "cpu") -> PointTransformer:
    """Builds the frozen source classifier and loads the public Point-MAE ModelNet40 weights."""
    model = PointTransformer()
    try:
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - full unpickling only for the exact public checkpoint bytes
        import hashlib

        if hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() != PINNED_CHECKPOINT_SHA256:
            raise
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state = state.get("base_model", state)
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def reset_batchnorm_statistics(model: nn.Module) -> None:
    """Make every BatchNorm layer normalise with the statistics of the current batch."""
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.running_mean = None
            m.running_var = None
