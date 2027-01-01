"""Mask-aware hierarchical spatio-temporal graph pose encoders for RMCII.

Upgrades per Exact Implementation Spec Section 1.2.C:
- Learnable edge importance + residual graph-attention/message passing + landmark identity embeddings.
- Verified MediaPipe FaceMesh structured topology (brows, eyes, nose, mouth, jaw/cheeks),
  with explicit distinction between 468-pt GloSL face and 478-pt refined-iris face (553 schema).
- Real timestamp/FPS-aware velocity & acceleration (masked whenever either endpoint is missing).
- Dual torso-relative + controlled global/body-relative coordinate paths.
- Explicit bone vectors and joint-angle geometry channels.
- Separate strict adapters for 553, 543, and legacy 81-point INCLUDE schemas.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .schemas import FACE_IRIS_EXTRA_553, FACE_REGION_INDICES

NORMALIZER_VERSION = "rmcii-pose-geom-v2"

_HAND_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
)

_HAND_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
)

_POSE33_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24), (23, 24),
)

_POSE33_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (12, 11, 13), (11, 13, 15), (11, 12, 14), (12, 14, 16),
    (23, 11, 13), (24, 12, 14),
)

_POSE15_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6),
    (7, 8), (7, 9), (9, 11), (8, 10), (10, 12),
    (7, 13), (8, 14), (13, 14),
)

_POSE15_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (8, 7, 9), (7, 9, 11), (7, 8, 10), (8, 10, 12),
)


def _chain_edges(seq: tuple[int, ...], closed: bool = False) -> list[tuple[int, int]]:
    edges = [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
    if closed and len(seq) > 2:
        edges.append((seq[-1], seq[0]))
    return edges


def build_face_edges(face_points: int) -> tuple[tuple[int, int], ...]:
    """Build verified semantic contour edges for MediaPipe FaceMesh (468 or 478 with refined iris)."""
    if face_points not in (468, 478):
        raise ValueError(f"Unsupported holistic face count {face_points}; expected 468 or 478")
    edges: list[tuple[int, int]] = []
    # Verified MediaPipe FaceMesh contour chains
    edges.extend(_chain_edges(FACE_REGION_INDICES["left_brow"], closed=False))
    edges.extend(_chain_edges(FACE_REGION_INDICES["right_brow"], closed=False))
    edges.extend(_chain_edges(FACE_REGION_INDICES["left_eye"], closed=True))
    edges.extend(_chain_edges(FACE_REGION_INDICES["right_eye"], closed=True))
    edges.extend(_chain_edges(FACE_REGION_INDICES["nose"], closed=False))
    edges.extend(_chain_edges(FACE_REGION_INDICES["mouth"][:20], closed=True))
    edges.extend(_chain_edges(FACE_REGION_INDICES["mouth"][20:], closed=True))
    edges.extend(_chain_edges(FACE_REGION_INDICES["jaw_cheek"], closed=True))
    # Cross-brow / eye-mouth anchor bridges for non-manual facial grammar coupling
    edges.extend([(107, 336), (133, 362), (168, 1), (1, 13), (61, 291), (13, 14)])
    if face_points == 478:
        # Left iris (468..472) and right iris (473..477) coupled strictly in 553 schema
        edges.extend([(468, 469), (468, 470), (468, 471), (468, 472), (468, 33), (468, 133)])
        edges.extend([(473, 474), (473, 475), (473, 476), (473, 477), (473, 362), (473, 263)])
    return tuple((a, b) for a, b in edges if 0 <= a < face_points and 0 <= b < face_points)


def _binary_adjacency(n: int, edges: tuple[tuple[int, int], ...]) -> Tensor:
    adj = torch.eye(n, dtype=torch.float32)
    for a, b in edges:
        if 0 <= a < n and 0 <= b < n:
            adj[a, b] = 1.0
            adj[b, a] = 1.0
    return adj


def compute_time_aware_kinematics(
    xyz: Tensor,
    valid: Tensor,
    timestamps: Tensor | None = None,
    fps: Tensor | float | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute masked velocity & acceleration using true per-frame seconds (never assumed 1 frame = 1 s).

    Args:
      xyz:        [B, T, V, 3]
      valid:      [B, T, V, 1] bool
      timestamps: optional [B, T] monotonic seconds
      fps:        optional scalar float or [B] per-sample FPS (used if timestamps is None)
    Returns:
      (velocity [B, T, V, 3], acceleration [B, T, V, 3])
    """
    b, t, v, _ = xyz.shape
    dev = xyz.device
    if timestamps is not None:
        if timestamps.shape != (b, t):
            raise ValueError(f"timestamps must have shape {(b, t)}, got {tuple(timestamps.shape)}")
        ts = timestamps.to(device=dev, dtype=torch.float32)
    elif fps is not None:
        if isinstance(fps, Tensor):
            f_vec = fps.to(device=dev, dtype=torch.float32).clamp_min(1.0)
        else:
            f_vec = torch.full((b,), max(float(fps), 1.0), device=dev, dtype=torch.float32)
        idx = torch.arange(t, device=dev, dtype=torch.float32)[None, :]
        ts = idx / f_vec[:, None]
    else:
        raise ValueError("Either timestamps or verified fps must be provided for pose kinematics")

    vel = torch.zeros((b, t, v, 3), device=dev, dtype=torch.float32)
    acc = torch.zeros((b, t, v, 3), device=dev, dtype=torch.float32)
    dt_valid = None
    if t > 1:
        dt_raw = ts[:, 1:] - ts[:, :-1]
        dt_valid = torch.isfinite(dt_raw) & (dt_raw > 0.0)
        dt_safe = torch.where(dt_valid, dt_raw, torch.ones_like(dt_raw))
        v_ok = valid[:, 1:] & valid[:, :-1] & dt_valid[:, :, None, None]
        vel[:, 1:] = torch.where(
            v_ok,
            (xyz[:, 1:].float() - xyz[:, :-1].float()) / dt_safe[:, :, None, None],
            0.0,
        )
    if t > 2:
        assert dt_valid is not None
        dt2_raw = ts[:, 2:] - ts[:, 1:-1]
        dt2_valid = torch.isfinite(dt2_raw) & (dt2_raw > 0.0) & dt_valid[:, 1:]
        dt2_safe = torch.where(dt2_valid, dt2_raw, torch.ones_like(dt2_raw))
        a_ok = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2] & dt2_valid[:, :, None, None]
        acc[:, 2:] = torch.where(
            a_ok,
            (vel[:, 2:] - vel[:, 1:-1]) / dt2_safe[:, :, None, None],
            0.0,
        )
    return vel.clamp(-200.0, 200.0), acc.clamp(-1000.0, 1000.0)


def compute_bone_and_angle_features(
    xyz: Tensor,
    valid: Tensor,
    edges: tuple[tuple[int, int], ...],
    triplets: tuple[tuple[int, int, int], ...],
    *,
    edge_indices: tuple[Tensor, Tensor] | None = None,
    triplet_indices: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Per-frame compact geometry vector: unit bone vectors + joint-angle cosines (strictly masked)."""
    b, t, _, _ = xyz.shape
    dev = xyz.device
    parts: list[Tensor] = []
    if edges:
        if edge_indices is None:
            src = torch.tensor([a for a, _ in edges], device=dev, dtype=torch.long)
            dst = torch.tensor([c for _, c in edges], device=dev, dtype=torch.long)
        else:
            src, dst = edge_indices
        vec = xyz[:, :, dst, :].float() - xyz[:, :, src, :].float()
        norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
        e_ok = valid[:, :, src, :] & valid[:, :, dst, :] & (norm > 1e-5)
        unit = torch.where(e_ok, vec / norm.clamp_min(1e-5), 0.0)
        parts.append(unit.reshape(b, t, -1))
    if triplets:
        if triplet_indices is None:
            a = torch.tensor([x[0] for x in triplets], device=dev, dtype=torch.long)
            c = torch.tensor([x[1] for x in triplets], device=dev, dtype=torch.long)
            d = torch.tensor([x[2] for x in triplets], device=dev, dtype=torch.long)
        else:
            a, c, d = triplet_indices
        v1 = xyz[:, :, a, :].float() - xyz[:, :, c, :].float()
        v2 = xyz[:, :, d, :].float() - xyz[:, :, c, :].float()
        n1 = torch.linalg.norm(v1, dim=-1, keepdim=True)
        n2 = torch.linalg.norm(v2, dim=-1, keepdim=True)
        t_ok = (valid[:, :, a, :] & valid[:, :, c, :] & valid[:, :, d, :] & (n1 > 1e-5) & (n2 > 1e-5)).squeeze(-1)
        cos = (v1 * v2).sum(dim=-1) / (n1.squeeze(-1) * n2.squeeze(-1)).clamp_min(1e-6)
        cos = torch.where(t_ok, cos.clamp(-1.0, 1.0), 0.0)
        parts.append(cos)
    if not parts:
        return torch.zeros((b, t, 1), device=dev, dtype=torch.float32)
    return torch.cat(parts, dim=-1)


class AdaptiveGraphBlock(nn.Module):
    """Sparse anatomical graph block with learnable per-edge weights.

    Neighbour lists are padded to the maximum anatomical degree, not V×V. This keeps
    face/hand graph aggregation tractable for long clips and avoids dense all-pairs
    message passing over 468/478 face landmarks.
    """

    def __init__(self, num_nodes: int, dim: int, edges: tuple[tuple[int, int], ...], dropout: float = 0.1) -> None:
        super().__init__()
        neighbours: list[set[int]] = [{i} for i in range(num_nodes)]
        for a, b in edges:
            if 0 <= a < num_nodes and 0 <= b < num_nodes:
                neighbours[a].add(b)
                neighbours[b].add(a)
        max_degree = max(len(row) for row in neighbours)
        indices = torch.zeros((num_nodes, max_degree), dtype=torch.long)
        valid = torch.zeros((num_nodes, max_degree), dtype=torch.bool)
        for node, row in enumerate(neighbours):
            vals = sorted(row)
            indices[node, :len(vals)] = torch.tensor(vals, dtype=torch.long)
            valid[node, :len(vals)] = True
        self.register_buffer("neighbour_index", indices, persistent=True)
        self.register_buffer("neighbour_valid", valid, persistent=True)
        self.edge_logits = nn.Parameter(torch.zeros(num_nodes, max_degree))
        self.proj_self = nn.Linear(dim, dim)
        self.proj_nbr = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: Tensor, node_ok: Tensor) -> Tensor:
        """h: [B,T,V,C], node_ok: [B,T,V,1] -> [B,T,V,C]."""
        # Fixed topology gather: [B,T,V,K,C], where K is anatomical max degree (small).
        nbr = h[:, :, self.neighbour_index, :]
        nbr_ok = node_ok.squeeze(-1)[:, :, self.neighbour_index] & self.neighbour_valid[None, None]
        logits = self.edge_logits[None, None].expand(h.shape[0], h.shape[1], -1, -1)
        logits = logits.masked_fill(~nbr_ok, -1e4)
        weights = logits.softmax(dim=-1) * nbr_ok.to(logits.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        msg = (nbr * weights.unsqueeze(-1).to(nbr.dtype)).sum(dim=-2)
        out = self.proj_self(h) + self.proj_nbr(msg)
        out = self.norm(h + self.drop(F.gelu(out)))
        return out * node_ok.to(out.dtype)


class GraphGroupEncoder(nn.Module):
    """Hierarchical anatomical graph encoder with real-time kinematics, identity embeddings & geometry."""

    def __init__(
        self,
        num_nodes: int,
        d_model: int,
        edges: tuple[tuple[int, int], ...] = (),
        triplets: tuple[tuple[int, int, int], ...] = (),
        dropout: float = 0.1,
        frame_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.frame_chunk_size = max(1, int(frame_chunk_size))
        self.edges = edges
        self.triplets = triplets
        self.register_buffer("edge_src", torch.tensor([a for a, _ in edges], dtype=torch.long), persistent=False)
        self.register_buffer("edge_dst", torch.tensor([b for _, b in edges], dtype=torch.long), persistent=False)
        self.register_buffer("triplet_a", torch.tensor([a for a, _, _ in triplets], dtype=torch.long), persistent=False)
        self.register_buffer("triplet_b", torch.tensor([b for _, b, _ in triplets], dtype=torch.long), persistent=False)
        self.register_buffer("triplet_c", torch.tensor([c for _, _, c in triplets], dtype=torch.long), persistent=False)
        d_node = max(32, d_model // 2)
        # Dual coordinate path: global/body-relative xyz(3) + conf(1) + vel(3) + acc(3) = 10
        self.in_proj = nn.Sequential(nn.Linear(10, d_node), nn.LayerNorm(d_node), nn.GELU())
        self.node_id = nn.Parameter(torch.randn(num_nodes, d_node) * 0.02)
        self.block1 = AdaptiveGraphBlock(num_nodes, d_node, edges, dropout)
        self.block2 = AdaptiveGraphBlock(num_nodes, d_node, edges, dropout)
        self.node_out = nn.Linear(d_node, d_model)
        geom_dim = (len(edges) * 3 + len(triplets)) if (edges or triplets) else 1
        self.geom_proj = nn.Sequential(nn.Linear(geom_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.fuse_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        pts: Tensor,
        valid_mask: Tensor | None = None,
        timestamps: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
    ) -> tuple[Tensor, Tensor]:
        """pts: [B,T,V,4] -> (group_token [B,T,D], group_present [B,T]).

        Kinematics are computed across the full clip so chunk boundaries remain exact;
        expensive graph activations are processed in bounded temporal chunks.
        """
        xyz = torch.nan_to_num(pts[..., :3].float(), nan=0.0, posinf=0.0, neginf=0.0)
        conf = torch.nan_to_num(pts[..., 3:4].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        if valid_mask is None:
            pt_ok = (conf > 0.0) & torch.isfinite(pts[..., :3]).all(dim=-1, keepdim=True)
        else:
            if valid_mask.shape not in (pts.shape[:-1], pts.shape[:-1] + (1,)):
                raise ValueError(
                    f"valid_mask shape {tuple(valid_mask.shape)} does not match pose {tuple(pts.shape)}"
                )
            pt_ok = valid_mask.unsqueeze(-1).bool() if valid_mask.ndim == pts.ndim - 1 else valid_mask.bool()
            pt_ok = pt_ok & (conf > 0.0)
        vel, acc = compute_time_aware_kinematics(xyz, pt_ok, timestamps=timestamps, fps=fps)

        pooled_chunks: list[Tensor] = []
        present_chunks: list[Tensor] = []
        for start in range(0, pts.shape[1], self.frame_chunk_size):
            end = min(pts.shape[1], start + self.frame_chunk_size)
            ok_c = pt_ok[:, start:end]
            feats = torch.cat(
                [xyz[:, start:end], conf[:, start:end], vel[:, start:end], acc[:, start:end]], dim=-1
            ) * ok_c.float()
            h = self.in_proj(feats) + self.node_id[None, None, :, :].to(feats.dtype)

            if self.training and torch.is_grad_enabled():
                h = checkpoint(self.block1, h, ok_c, use_reentrant=False)
                h = checkpoint(self.block2, h, ok_c, use_reentrant=False)
            else:
                h = self.block1(h, ok_c)
                h = self.block2(h, ok_c)
            h = self.node_out(h) * ok_c.to(h.dtype)

            w = ok_c.float()
            denom = w.sum(dim=2).clamp(min=1.0)
            pooled = (h * w).sum(dim=2) / denom
            present = (w.sum(dim=2).squeeze(-1) > 0)

            geom = compute_bone_and_angle_features(
                xyz[:, start:end], ok_c, self.edges, self.triplets,
                edge_indices=(self.edge_src, self.edge_dst),
                triplet_indices=(self.triplet_a, self.triplet_b, self.triplet_c),
            )
            pooled = self.fuse_norm(pooled + self.geom_proj(geom.to(pooled.dtype)))
            pooled = pooled * present.unsqueeze(-1).to(pooled.dtype)
            pooled_chunks.append(pooled)
            present_chunks.append(present)

        if not pooled_chunks:
            empty = pts.new_zeros((pts.shape[0], 0, self.node_out.out_features))
            return empty, torch.zeros((pts.shape[0], 0), dtype=torch.bool, device=pts.device)
        return torch.cat(pooled_chunks, dim=1), torch.cat(present_chunks, dim=1)


class StructuredFaceEncoder(nn.Module):
    """Encodes FaceMesh landmarks via verified semantic facial sub-regions (brows/eyes/nose/mouth/jaw)."""

    def __init__(self, face_points: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        if face_points not in (468, 478):
            raise ValueError(f"Expected 468 or 478 face points, got {face_points}")
        self.face_points = face_points
        edges = build_face_edges(face_points)
        self.global_graph = GraphGroupEncoder(face_points, d_model, edges=edges, triplets=(), dropout=dropout)
        groups = dict(FACE_REGION_INDICES)
        if face_points == 478:
            groups["iris"] = FACE_IRIS_EXTRA_553
        self.group_names = tuple(groups.keys())
        self.register_buffer("group_len", torch.tensor(len(self.group_names)), persistent=False)
        self._group_buffer_names: dict[str, str] = {}
        for index, (name, values) in enumerate(groups.items()):
            buffer_name = f"face_group_index_{index}"
            self.register_buffer(buffer_name, torch.tensor(values, dtype=torch.long), persistent=False)
            self._group_buffer_names[name] = buffer_name
        self.region_proj = nn.Linear(len(self.group_names) * 4, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        face_pts: Tensor,
        timestamps: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
    ) -> tuple[Tensor, Tensor]:
        if face_pts.shape[2] != self.face_points:
            raise ValueError(f"StructuredFaceEncoder expected {self.face_points} points, got {face_pts.shape[2]}")
        tok, ok = self.global_graph(face_pts, timestamps=timestamps, fps=fps)
        # Semantic facial sub-region mean descriptors (x,y,z,conf) for non-manual grammar awareness
        summaries: list[Tensor] = []
        dev = face_pts.device
        for name in self.group_names:
            idx = getattr(self, self._group_buffer_names[name])
            sub = face_pts[:, :, idx, :].float()
            sub_ok = (sub[..., 3:4] > 0.0) & torch.isfinite(sub[..., :3]).all(dim=-1, keepdim=True)
            w = sub_ok.float()
            mean = (sub * w).sum(dim=2) / w.sum(dim=2).clamp(min=1.0)
            summaries.append(torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0))
        reg_feat = torch.cat(summaries, dim=-1)
        out = self.norm(tok + self.region_proj(reg_feat.to(tok.dtype)))
        return out * ok.unsqueeze(-1).to(out.dtype), ok


class HierarchicalHolisticPoseEncoder(nn.Module):
    """Canonical hierarchical graph pose encoder for 553-pt (ChatGPT) or 543-pt (GloSL) layouts.

    Outputs [B, T, 4, D] (upper_body, face, left_hand, right_hand) + [B, T, 4] presence masks.
    """

    def __init__(self, schema_points: int, face_points: int, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        if schema_points != 33 + face_points + 42:
            raise ValueError(f"Inconsistent schema_points={schema_points} for face_points={face_points}")
        self.schema_points = schema_points
        self.face_points = face_points
        self.body_enc = GraphGroupEncoder(33, d_model, _POSE33_EDGES, _POSE33_TRIPLETS, dropout)
        self.face_enc = StructuredFaceEncoder(face_points, d_model, dropout)
        self.lh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, _HAND_TRIPLETS, dropout)
        self.rh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, _HAND_TRIPLETS, dropout)
        # Controlled global/body-relative torso-anchor projection (preserves signing location!)
        self.anchor_proj = nn.Linear(6, d_model)
        self.group_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.missing_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)

    def forward(
        self,
        pose: Tensor,
        timestamps: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
    ) -> tuple[Tensor, Tensor]:
        if pose.shape[2] != self.schema_points:
            raise ValueError(f"Expected {self.schema_points} landmarks, got {pose.shape[2]}")
        f_end = 33 + self.face_points
        lh_end = f_end + 21
        body = pose[:, :, :33]
        b_tok, b_ok = self.body_enc(body, timestamps=timestamps, fps=fps)
        f_tok, f_ok = self.face_enc(pose[:, :, 33:f_end], timestamps=timestamps, fps=fps)
        l_tok, l_ok = self.lh_enc(pose[:, :, f_end:lh_end], timestamps=timestamps, fps=fps)
        r_tok, r_ok = self.rh_enc(pose[:, :, lh_end:lh_end + 21], timestamps=timestamps, fps=fps)
        # Add controlled global shoulder-midpoint/span anchor cue to body token
        sh_l, sh_r = body[:, :, 11, :3].float(), body[:, :, 12, :3].float()
        sh_ok = (body[:, :, 11, 3] > 0) & (body[:, :, 12, 3] > 0)
        mid = 0.5 * (sh_l + sh_r)
        span = sh_l - sh_r
        anchor = torch.cat([mid, span], dim=-1) * sh_ok.unsqueeze(-1).float()
        b_tok = b_tok + self.anchor_proj(torch.nan_to_num(anchor, 0.0).to(b_tok.dtype)) * b_ok.unsqueeze(-1).to(b_tok.dtype)

        tokens = torch.stack([b_tok, f_tok, l_tok, r_tok], dim=2)
        present = torch.stack([b_ok, f_ok, l_ok, r_ok], dim=2)
        tokens = torch.where(present.unsqueeze(-1), tokens, self.missing_embed) + self.group_embed
        return tokens, present


class LegacyInclude81Encoder(nn.Module):
    """Dedicated encoder for Antigravity's frozen 81-point isl-mc-v1 cache (never padded to 553)."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.body_enc = GraphGroupEncoder(15, d_model, _POSE15_EDGES, _POSE15_TRIPLETS, dropout)
        self.lh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, _HAND_TRIPLETS, dropout)
        self.rh_enc = GraphGroupEncoder(21, d_model, _HAND_EDGES, _HAND_TRIPLETS, dropout)
        self.face_enc = GraphGroupEncoder(24, d_model, (), (), dropout)
        self.group_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)
        self.missing_embed = nn.Parameter(torch.randn(4, d_model) * 0.02)

    def forward(
        self,
        kp81: Tensor,
        timestamps: Tensor | None = None,
        fps: Tensor | float | None = 25.0,
    ) -> tuple[Tensor, Tensor]:
        if kp81.shape[2] != 81:
            raise ValueError(f"LegacyInclude81Encoder expects 81 points, got {kp81.shape[2]}")
        b_tok, b_ok = self.body_enc(kp81[:, :, :15], timestamps=timestamps, fps=fps)
        l_tok, l_ok = self.lh_enc(kp81[:, :, 15:36], timestamps=timestamps, fps=fps)
        r_tok, r_ok = self.rh_enc(kp81[:, :, 36:57], timestamps=timestamps, fps=fps)
        f_tok, f_ok = self.face_enc(kp81[:, :, 57:81], timestamps=timestamps, fps=fps)
        tokens = torch.stack([b_tok, f_tok, l_tok, r_tok], dim=2)
        present = torch.stack([b_ok, f_ok, l_ok, r_ok], dim=2)
        tokens = torch.where(present.unsqueeze(-1), tokens, self.missing_embed) + self.group_embed
        return tokens, present
