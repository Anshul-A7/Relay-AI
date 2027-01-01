"""Reliability-aware cross-modal fusion & dual offline/causal Conformer temporal encoder."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _sinusoid(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


class ReliabilityAwareFusion(nn.Module):
    """Fuses optional RGB tokens [B, T, 5, D] and pose group tokens [B, T, 4, D].

    Handles RGB+pose, pose-only, and RGB-only batches explicitly via learned missing-modality
    tokens, reliability gating, and training-time modality dropout.
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1, mod_dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.mod_dropout = mod_dropout
        self.missing_rgb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.missing_pose = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.gate = nn.Sequential(nn.Linear(d_model * 2 + 2, d_model), nn.GELU(), nn.Linear(d_model, 2))
        self.out_proj = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))

    def forward(
        self,
        rgb_tokens: Tensor | None,
        rgb_mask: Tensor | None,
        pose_tokens: Tensor | None,
        pose_mask: Tensor | None,
    ) -> tuple[Tensor, dict[str, float]]:
        ref = rgb_tokens if rgb_tokens is not None else pose_tokens
        if ref is None:
            raise ValueError("At least one of rgb_tokens or pose_tokens must be provided")
        b, t = ref.shape[:2]
        dev, dtype = ref.device, ref.dtype

        has_rgb = torch.zeros((b, t), device=dev, dtype=torch.bool) if rgb_tokens is None else (
            rgb_mask.any(dim=-1) if rgb_mask is not None else torch.ones((b, t), device=dev, dtype=torch.bool)
        )
        has_pose = torch.zeros((b, t), device=dev, dtype=torch.bool) if pose_tokens is None else (
            pose_mask.any(dim=-1) if pose_mask is not None else torch.ones((b, t), device=dev, dtype=torch.bool)
        )

        # Modality dropout during training (never drop both modalities on the same item)
        if self.training and self.mod_dropout > 0 and rgb_tokens is not None and pose_tokens is not None:
            drop_r = (torch.rand(b, 1, device=dev) < self.mod_dropout) & has_pose
            drop_p = (torch.rand(b, 1, device=dev) < self.mod_dropout) & has_rgb & (~drop_r)
            has_rgb = has_rgb & (~drop_r)
            has_pose = has_pose & (~drop_p)

        if rgb_tokens is not None:
            r_w = rgb_mask.float().unsqueeze(-1) if rgb_mask is not None else torch.ones_like(rgb_tokens[..., :1])
            r_pool = (rgb_tokens * r_w).sum(dim=2) / r_w.sum(dim=2).clamp(min=1.0)
        else:
            r_pool = self.missing_rgb.expand(b, t, -1).to(dtype)

        if pose_tokens is not None:
            p_w = pose_mask.float().unsqueeze(-1) if pose_mask is not None else torch.ones_like(pose_tokens[..., :1])
            p_pool = (pose_tokens * p_w).sum(dim=2) / p_w.sum(dim=2).clamp(min=1.0)
        else:
            p_pool = self.missing_pose.expand(b, t, -1).to(dtype)

        # Cross-attend pose query over RGB tokens when both exist
        if rgb_tokens is not None and pose_tokens is not None:
            q = pose_tokens.reshape(b * t, pose_tokens.shape[2], self.d_model)
            kv = rgb_tokens.reshape(b * t, rgb_tokens.shape[2], self.d_model)
            ca, _ = self.cross_attn(q, kv, kv, need_weights=False)
            p_pool = self.norm1(p_pool + ca.reshape(b, t, pose_tokens.shape[2], self.d_model).mean(dim=2))

        gate_in = torch.cat([r_pool, p_pool, has_rgb.float().unsqueeze(-1), has_pose.float().unsqueeze(-1)], dim=-1)
        g_logits = self.gate(gate_in)
        # Hard-mask absent modalities
        g_logits = g_logits.masked_fill(~torch.stack([has_rgb, has_pose], dim=-1), -1e4)
        g_w = g_logits.softmax(dim=-1)
        fused = g_w[..., 0:1] * r_pool + g_w[..., 1:2] * p_pool
        diag = {
            "rgb_gate_mean": float(g_w[..., 0].detach().mean()),
            "pose_gate_mean": float(g_w[..., 1].detach().mean()),
        }
        return self.out_proj(fused), diag


class ConformerTemporalBlock(nn.Module):
    """Supports both offline bidirectional (causal=False) and streaming causal (causal=True) modes."""

    def __init__(self, d_model: int, nhead: int = 4, conv_kernel: int = 15, dropout: float = 0.15) -> None:
        super().__init__()
        self.conv_kernel = conv_kernel

        def _ff() -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model * 4),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 4, d_model),
                nn.Dropout(dropout),
            )

        self.ff1, self.ff2 = _ff(), _ff()
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * 2, 1)
        self.dw = nn.Conv1d(d_model, d_model, conv_kernel, padding=0, groups=d_model)
        self.mid_norm = nn.LayerNorm(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, src_pad: Tensor, causal: bool = False) -> Tensor:
        x = x + 0.5 * self.ff1(x)
        q = self.attn_norm(x)
        t = x.shape[1]
        attn_mask = (
            torch.triu(torch.ones((t, t), device=x.device, dtype=torch.bool), diagonal=1) if causal else None
        )
        x = x + self.attn(q, q, q, attn_mask=attn_mask, key_padding_mask=src_pad, need_weights=False)[0]
        c = self.conv_norm(x).masked_fill(src_pad.unsqueeze(-1), 0).transpose(1, 2)
        c = F.glu(self.pw1(c), dim=1)
        if causal:
            c = F.pad(c, (self.conv_kernel - 1, 0))
        else:
            pad_l = (self.conv_kernel - 1) // 2
            pad_r = self.conv_kernel - 1 - pad_l
            c = F.pad(c, (pad_l, pad_r))
        c = F.silu(self.mid_norm(self.dw(c).transpose(1, 2))).transpose(1, 2)
        x = x + self.pw2(c).transpose(1, 2)
        return self.out_norm(x + 0.5 * self.ff2(x))


class TemporalConformerEncoder(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 4, num_layers: int = 4, stride: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.stride = stride
        self.downsample = nn.Conv1d(d_model, d_model, kernel_size=3, stride=stride, padding=1)
        self.layers = nn.ModuleList(
            ConformerTemporalBlock(d_model, nhead, conv_kernel=15, dropout=dropout) for _ in range(num_layers)
        )

    def forward(self, x: Tensor, lengths: Tensor, causal: bool = False) -> tuple[Tensor, Tensor]:
        y = self.downsample(x.transpose(1, 2)).transpose(1, 2)
        enc_lens = (lengths + self.stride - 1) // self.stride
        t = y.shape[1]
        pad = torch.arange(t, device=y.device)[None, :] >= enc_lens[:, None]
        y = y + _sinusoid(t, self.d_model, y.device, y.dtype)
        for layer in self.layers:
            y = layer(y, pad, causal=causal)
        return y, pad
