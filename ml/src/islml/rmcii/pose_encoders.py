"""Mask-aware hierarchical spatio-temporal graph pose encoders for RMCII.

Separate explicit encoders for:
1. Canonical mediapipe-holistic-553x4-v1 (33 pose, 478 face, 21 LH, 21 RH)
2. GloSL glosl-holistic-543x4-v1 (33 pose, 468 face, 21 LH, 21 RH)
3. Legacy INCLUDE isl-mc-v1 (81 points — NEVER padded/relabelled as 553!)
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Anatomical edge lists (undirected edges represented symmetrically inside normalized adjacency)
_HAND_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)

_POSE33_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
)

_POSE15_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6),
    (7, 8), (7, 9), (9, 11), (8, 10), (10, 12),
    (7, 13), (8, 14), (13, 14),
)


def _norm_adjacency(n: int, edges: tuple[tuple[int, int], ...]) -> Tensor:
    adj = torch.eye(n, dtype=torch.float32)
    for a, b in edges:
        if 0 <= a < n and 0 <= b < n:
            adj[a, b] = 1.0
            adj[b, a] = 1.0
    deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return adj / deg


class GraphGroupEncoder(nn.Module):
    """Spatial graph conv + velocity/acceleration + masked mean pooling for one anatomical group."""

    def __init__(self, num_nodes: int, d_model: int, edges: tuple[tuple[int, int], ...] = (), dropout: float = 0.1) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.register_buffer("adj", _norm_adjacency(num_nodes, edges), persistent=False)
        # Per-node features: x,y,z,conf + vx,vy,vz + ax,ay,az = 10 channels
        self.in_proj = nn.Sequential(nn.Linear(10, d_model // 2), nn.LayerNorm(d_model // 2), nn.GELU())
        self.gcn1 = nn.Linear(d_model // 2, d_model // 2)
        self.gcn2 = nn.Linear(d_model // 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, pts: Tensor, valid_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """pts: [B, T, V, 4] (x,y,z,conf) -> (group_token [B, T, D], group_present [B, T])."""
        b, t, v, _ = pts.shape
        xyz = pts[..., :3].float()
        conf = pts[..., 3:4].float()
        vel = torch.zeros_like(xyz)
        acc = torch.zeros_like(xyz)
        if t > 1:
            vel[:, 1:] = xyz[:, 1:] - xyz[:, :-1]
        if t > 2:
            acc[:, 2:] = vel[:, 2:] - vel[:, 1:-1]
        if valid_mask is None:
            pt_ok = (conf > 0.0) | (xyz.abs().sum(dim=-1, keepdim=True) > 1e-6)
        else:
            pt_ok = valid_mask.unsqueeze(-1).bool()
        feats = torch.cat([xyz, conf, vel, acc], dim=-1) * pt_ok.float()
        h = self.in_proj(feats)
        adj = self.adj.to(h.dtype)
        # Spatial graph message passing (einsum over nodes V)
        h = F.gelu(self.gcn1(torch.einsum("ij,btjc->btic", adj, h)))
        h = self.drop(h)
        h = self.norm(F.gelu(self.gcn2(torch.einsum("ij,btjc->btic", adj, h))))
        w = pt_ok.float()
        denom = w.sum(dim=2).clamp(min=1.0)
        pooled = (h * w).sum(dim=2) / denom
        present = (w.sum(dim=2).squeeze(-1) > 0)
        pooled = pooled * present.unsqueeze(-1).to(pooled.dtype)
        return pooled, present


class HierarchicalHolisticPoseEncoder(nn.Module):
    """Canonical hierarchical graph pose encoder for 553-pt (ChatGPT Source) or 543-pt (GloSL) layouts.

    Outputs 4 anatomical group tokens per frame: [B, T, 4, D] (body, face, left_hand, right_hand)
    plus their availability mask [B, T, 4].
    """

    def __init__(self, schema_points: int, face_points: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.schema_points = schema_points
        self.face_points = face_points
        self.body_enc = GraphGroupEncoder(33, d_model, _POSE33_EDGES, dropout)
        self.face_enc = GraphGroupEncoder(face_points, d_model, (), dropout)  # dense group pooling on face
        self.lh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, dropout)
        self.rh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, dropout)
        self.group_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.missing_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)

    def forward(self, pose: Tensor) -> tuple[Tensor, Tensor]:
        """pose: [B, T, V, 4] where V == 553 or 543."""
        if pose.shape[2] != self.schema_points:
            raise ValueError(f"Expected {self.schema_points} landmarks, got {pose.shape[2]}")
        f_end = 33 + self.face_points
        lh_end = f_end + 21
        b_tok, b_ok = self.body_enc(pose[:, :, :33])
        f_tok, f_ok = self.face_enc(pose[:, :, 33:f_end])
        l_tok, l_ok = self.lh_enc(pose[:, :, f_end:lh_end])
        r_tok, r_ok = self.rh_enc(pose[:, :, lh_end:lh_end + 21])
        tokens = torch.stack([b_tok, f_tok, l_tok, r_tok], dim=2)
        present = torch.stack([b_ok, f_ok, l_ok, r_ok], dim=2)
        tokens = torch.where(present.unsqueeze(-1), tokens, self.missing_embed) + self.group_embed
        return tokens, present


class LegacyInclude81Encoder(nn.Module):
    """Dedicated encoder for Antigravity's frozen 81-point isl-mc-v1 cache.

    Explicitly preserves its 81-point schema (15 pose, 21 LH, 21 RH, 24 face) and NEVER
    fabricates or zero-pads the missing 472 holistic points.
    """

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.body_enc = GraphGroupEncoder(15, d_model, _POSE15_EDGES, dropout)
        self.lh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, dropout)
        self.rh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, dropout)
        self.face_enc = GraphGroupEncoder(24, d_model, (), dropout)
        self.group_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.missing_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)

    def forward(self, kp81: Tensor) -> tuple[Tensor, Tensor]:
        """kp81: [B, T, 81, 4] -> ([B, T, 4, D], [B, T, 4]). Order aligned to (body, face, lh, rh)."""
        if kp81.shape[2] != 81:
            raise ValueError(f"LegacyInclude81Encoder expects 81 points, got {kp81.shape[2]}")
        b_tok, b_ok = self.body_enc(kp81[:, :, :15])
        l_tok, l_ok = self.lh_enc(kp81[:, :, 15:36])
        r_tok, r_ok = self.rh_enc(kp81[:, :, 36:57])
        f_tok, f_ok = self.face_enc(kp81[:, :, 57:81])
        tokens = torch.stack([b_tok, f_tok, l_tok, r_tok], dim=2)
        present = torch.stack([b_ok, f_ok, l_ok, r_ok], dim=2)
        tokens = torch.where(present.unsqueeze(-1), tokens, self.missing_embed) + self.group_embed
        return tokens, present
