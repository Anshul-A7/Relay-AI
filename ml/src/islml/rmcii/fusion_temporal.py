"""Region-aligned cross-modal fusion & genuinely stateful causal Conformer temporal encoder.

Upgrades per Exact Implementation Spec Section 1.2.D:
- RegionAlignedCrossModalFusion: preserves global/upper_body/face/left_hand/right_hand token
  correspondence via per-region cross-attention before aggregation.
- Hard invalid-frame masking: when BOTH RGB and pose are absent on a frame, outputs strictly
  zero and frame_valid=False (fixes the old 0.5/0.5 softmax bug!).
- Strictly causal left-only downsampling (fixes symmetric padding=1 future leakage!).
- Persistent StreamingState across chunks: attention K/V cache, conv history (k-1), downsampling
  stride phase + pending tail frame, positional offset, last timestamp, and validity history.
- LongSequenceWindowAggregator for sequences up to 2,370+ frames without silent tail truncation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _sinusoid_offset(length: int, dim: int, offset: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    pos = (torch.arange(length, device=device, dtype=torch.float32) + float(offset)).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.to(dtype)


class RegionAlignedCrossModalFusion(nn.Module):
    """Per-region token cross-attention with confidence gating & hard all-missing frame rejection.

    RGB tokens:  [B, T, 5, D] (global, upper_body, face, left_hand, right_hand)
    Pose tokens: [B, T, 4, D] (upper_body, face, left_hand, right_hand)
    """

    def __init__(self, d_model: int, nhead: int = 4, dropout: float = 0.1, mod_dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
        self.mod_dropout = mod_dropout
        self.missing_rgb = nn.Parameter(torch.randn(1, 1, 5, d_model) * 0.02)
        self.missing_pose = nn.Parameter(torch.randn(1, 1, 4, d_model) * 0.02)
        # Region-wise cross-attention (4 body/face/LH/RH slots attend symmetrically)
        self.p2r_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.r2p_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_p = nn.LayerNorm(d_model)
        self.norm_r = nn.LayerNorm(d_model)
        # Per-region reliability gate (RGB region vs Pose region)
        self.reg_gate = nn.Sequential(nn.Linear(d_model * 2 + 2, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))
        self.ctx_proj = nn.Sequential(nn.Linear(d_model * 5, d_model), nn.LayerNorm(d_model), nn.Dropout(dropout))

    def forward(
        self,
        rgb_tokens: Tensor | None,
        rgb_mask: Tensor | None,
        pose_tokens: Tensor | None,
        pose_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, dict[str, float]]:
        """Returns (fused [B, T, D], frame_valid [B, T] bool, diag dict)."""
        ref = rgb_tokens if rgb_tokens is not None else pose_tokens
        if ref is None:
            raise ValueError("At least one of rgb_tokens or pose_tokens must be provided")
        b, t = ref.shape[:2]
        dev, dtype = ref.device, ref.dtype

        if rgb_tokens is None:
            r_tok = self.missing_rgb.expand(b, t, 5, -1).to(dtype)
            r_ok = torch.zeros((b, t, 5), device=dev, dtype=torch.bool)
        else:
            r_tok = rgb_tokens
            r_ok = rgb_mask.bool() if rgb_mask is not None else torch.ones((b, t, 5), device=dev, dtype=torch.bool)

        if pose_tokens is None:
            p_tok = self.missing_pose.expand(b, t, 4, -1).to(dtype)
            p_ok = torch.zeros((b, t, 4), device=dev, dtype=torch.bool)
        else:
            p_tok = pose_tokens
            p_ok = pose_mask.bool() if pose_mask is not None else torch.ones((b, t, 4), device=dev, dtype=torch.bool)

        has_rgb_any = r_ok.any(dim=-1)   # [B, T]
        has_pose_any = p_ok.any(dim=-1)  # [B, T]

        # Training-time modality dropout: NEVER drop both present modalities on the same frame!
        if self.training and self.mod_dropout > 0 and rgb_tokens is not None and pose_tokens is not None:
            drop_r = (torch.rand(b, 1, device=dev) < self.mod_dropout) & has_pose_any
            drop_p = (torch.rand(b, 1, device=dev) < self.mod_dropout) & has_rgb_any & (~drop_r)
            r_ok = r_ok & (~drop_r.unsqueeze(-1))
            p_ok = p_ok & (~drop_p.unsqueeze(-1))
            has_rgb_any = r_ok.any(dim=-1)
            has_pose_any = p_ok.any(dim=-1)

        frame_valid = has_rgb_any | has_pose_any  # [B, T]

        # Split RGB global [B,T,1,D] vs 4 anatomical regions [B,T,4,D] aligned 1:1 with pose
        r_glob = r_tok[:, :, 0, :] * r_ok[:, :, 0:1].to(dtype)
        r_reg = r_tok[:, :, 1:, :]
        r_reg_ok = r_ok[:, :, 1:]

        # Token-level bidirectional cross-attention strictly on frames where BOTH exist
        both_ok = (has_rgb_any & has_pose_any)  # [B, T]
        # Keep tensor shapes static for XLA/TPU compilation. Invalid rows are computed but
        # discarded with where; no data-dependent boolean gather/scatter is performed.
        p_ca, _ = self.p2r_attn(
            p_tok.reshape(b * t, 4, self.d_model),
            r_reg.reshape(b * t, 4, self.d_model),
            r_reg.reshape(b * t, 4, self.d_model),
            need_weights=False,
        )
        r_ca, _ = self.r2p_attn(
            r_reg.reshape(b * t, 4, self.d_model),
            p_tok.reshape(b * t, 4, self.d_model),
            p_tok.reshape(b * t, 4, self.d_model),
            need_weights=False,
        )
        p_candidate = self.norm_p(p_tok + p_ca.reshape(b, t, 4, self.d_model))
        r_candidate = self.norm_r(r_reg + r_ca.reshape(b, t, 4, self.d_model))
        p_int = torch.where(both_ok[..., None, None], p_candidate, p_tok)
        r_int = torch.where(both_ok[..., None, None], r_candidate, r_reg)

        # Per-region reliability gate; STRICTLY ZERO where BOTH region tokens are missing!
        reg_any = r_reg_ok | p_ok  # [B, T, 4]
        gate_in = torch.cat([r_int, p_int, r_reg_ok.to(dtype).unsqueeze(-1), p_ok.to(dtype).unsqueeze(-1)], dim=-1)
        g_logits = self.reg_gate(gate_in)  # [B, T, 4, 2]
        absent_pair = ~torch.stack([r_reg_ok, p_ok], dim=-1)
        g_logits = g_logits.masked_fill(absent_pair, -1e4)
        # Prevent meaningless 0.5/0.5 softmax when both are missing!
        g_w = g_logits.softmax(dim=-1) * reg_any.unsqueeze(-1).to(dtype)
        fused_reg = g_w[..., 0:1] * r_int + g_w[..., 1:2] * p_int  # [B, T, 4, D]
        fused_reg = fused_reg * reg_any.unsqueeze(-1).to(dtype)

        # Concatenate global + 4 region-aligned tokens (preserves slot identity without mean-pooling!)
        cat = torch.cat([r_glob, fused_reg.reshape(b, t, 4 * self.d_model)], dim=-1)
        fused = self.ctx_proj(cat) * frame_valid.unsqueeze(-1).to(dtype)

        with torch.no_grad():
            denom = reg_any.float().sum().clamp_min(1.0)
            rgb_g = (g_w[..., 0].float() * reg_any.float()).sum() / denom
            pose_g = (g_w[..., 1].float() * reg_any.float()).sum() / denom
            diag = {
                "rgb_gate_mean": rgb_g.detach(),
                "pose_gate_mean": pose_g.detach(),
                "valid_frame_frac": frame_valid.float().mean().detach(),
            }
        return fused, frame_valid, diag


# Backward-compatible wrapper preserving earlier tuple signature for callers expecting (fused, diag)
class ReliabilityAwareFusion(RegionAlignedCrossModalFusion):
    def forward(self, rgb_tokens, rgb_mask, pose_tokens, pose_mask):  # type: ignore[override]
        fused, _, diag = super().forward(rgb_tokens, rgb_mask, pose_tokens, pose_mask)
        return fused, diag


@dataclass
class StreamingState:
    """Persistent state carried across causal chunks of TemporalConformerEncoder."""

    down_hist: Tensor | None = None          # last (down_k - 1) input frames for left-only conv
    stride_rem: int = 0                      # phase offset into stride-S downsampling
    pos_offset: int = 0                      # global encoded position offset
    last_timestamp: Tensor | None = None
    pose_tail: Tensor | None = None          # last 2 raw pose frames for exact velocity/acc across chunks
    ts_tail: Tensor | None = None            # last 2 timestamps (seconds) paired with pose_tail
    kv_caches: list[tuple[Tensor, Tensor, Tensor]] = field(default_factory=list)  # (k, v, valid_mask) per layer
    conv_caches: list[Tensor] = field(default_factory=list)                       # last (conv_k - 1) per layer


class ConformerTemporalBlock(nn.Module):
    """Dual offline bidirectional and strictly causal stateful Conformer block."""

    def __init__(self, d_model: int, nhead: int = 4, conv_kernel: int = 15, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = d_model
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

    def forward(self, x: Tensor, src_pad: Tensor, causal: bool = False, max_context: int | None = None) -> Tensor:
        x = x + 0.5 * self.ff1(x)
        q = self.attn_norm(x)
        t = x.shape[1]
        attn_mask = None
        if causal:
            rows = torch.arange(t, device=x.device)[:, None]
            cols = torch.arange(t, device=x.device)[None, :]
            attn_mask = cols > rows
            if max_context is not None and max_context > 0:
                # Match forward_chunk: retain at most max_context prior keys plus self.
                attn_mask = attn_mask | (cols < (rows - max_context))
        # Guard fully padded rows without data-dependent indexing (XLA static-shape safe).
        all_pad = src_pad.all(dim=1, keepdim=True)
        safe_pad = torch.cat([src_pad[:, :1] & (~all_pad), src_pad[:, 1:]], dim=1)
        x = x + self.attn(q, q, q, attn_mask=attn_mask, key_padding_mask=safe_pad, need_weights=False)[0]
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
        out = self.out_norm(x + 0.5 * self.ff2(x))
        return out.masked_fill(src_pad.unsqueeze(-1), 0.0)

    def forward_chunk(
        self,
        x_chunk: Tensor,
        valid_chunk: Tensor,
        kv_cache: tuple[Tensor, Tensor, Tensor] | None,
        conv_cache: Tensor | None,
        max_cache_len: int = 256,
    ) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor], Tensor]:
        """Strictly causal stateful chunk step matching offline causal 1-pass execution."""
        b, tc, _ = x_chunk.shape
        x = x_chunk + 0.5 * self.ff1(x_chunk)
        q_cur = self.attn_norm(x)
        if kv_cache is not None:
            k_all = torch.cat([kv_cache[0], q_cur], dim=1)
            v_all = torch.cat([kv_cache[1], q_cur], dim=1)
            ok_all = torch.cat([kv_cache[2], valid_chunk], dim=1)
        else:
            k_all, v_all, ok_all = q_cur, q_cur, valid_chunk
        tp = k_all.shape[1] - tc
        # Causal mask over full [cache | current] sequence
        rows = torch.arange(tc, device=x.device)[:, None] + tp
        cols = torch.arange(tp + tc, device=x.device)[None, :]
        attn_mask = (cols > rows) | (cols < (rows - max_cache_len))
        pad_all = ~ok_all
        all_pad = pad_all.all(dim=1, keepdim=True)
        pad_all = torch.cat([pad_all[:, :1] & (~all_pad), pad_all[:, 1:]], dim=1)
        attn_out = self.attn(q_cur, k_all, v_all, attn_mask=attn_mask, key_padding_mask=pad_all, need_weights=False)[0]
        x = x + attn_out

        # Stateful left-only depthwise convolution cache (holds exact GLU-activated k-1 frames)
        c_cur = self.conv_norm(x).masked_fill((~valid_chunk).unsqueeze(-1), 0.0).transpose(1, 2)
        glu_cur = F.glu(self.pw1(c_cur), dim=1)  # [B, D, Tc]
        if conv_cache is not None:
            glu_cat = torch.cat([conv_cache, glu_cur], dim=2)
        else:
            glu_cat = F.pad(glu_cur, (self.conv_kernel - 1, 0))
        if glu_cat.shape[2] < self.conv_kernel + tc - 1:
            glu_cat = F.pad(glu_cat, (self.conv_kernel + tc - 1 - glu_cat.shape[2], 0))
        new_conv_cache = glu_cat[:, :, -(self.conv_kernel - 1):].detach()
        dw_in = glu_cat[:, :, -(tc + self.conv_kernel - 1):]
        c_out = F.silu(self.mid_norm(self.dw(dw_in).transpose(1, 2))).transpose(1, 2)
        x = x + self.pw2(c_out).transpose(1, 2)
        out = self.out_norm(x + 0.5 * self.ff2(x)).masked_fill((~valid_chunk).unsqueeze(-1), 0.0)

        new_kv = (
            k_all[:, -max_cache_len:].detach(),
            v_all[:, -max_cache_len:].detach(),
            ok_all[:, -max_cache_len:].detach(),
        )
        return out, new_kv, new_conv_cache


class TemporalConformerEncoder(nn.Module):
    """Dual offline bidirectional and strictly causal stateful temporal Conformer."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        stride: int = 2,
        dropout: float = 0.15,
        down_kernel: int = 3,
        max_cache_len: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.stride = stride
        self.down_kernel = down_kernel
        self.max_cache_len = max_cache_len
        # Padding handled EXPLICITLY (symmetric offline, left-only causal — ZERO future leakage!)
        self.downsample = nn.Conv1d(d_model, d_model, kernel_size=down_kernel, stride=1, padding=0)
        self.layers = nn.ModuleList(
            ConformerTemporalBlock(d_model, nhead, conv_kernel=15, dropout=dropout) for _ in range(num_layers)
        )

    def _downsample_full(self, x: Tensor, valid: Tensor, causal: bool) -> tuple[Tensor, Tensor]:
        xc = x.masked_fill((~valid).unsqueeze(-1), 0.0).transpose(1, 2)  # [B, D, T]
        if causal:
            xc = F.pad(xc, (self.down_kernel - 1, 0))
        else:
            pl = (self.down_kernel - 1) // 2
            pr = self.down_kernel - 1 - pl
            xc = F.pad(xc, (pl, pr))
        y_all = self.downsample(xc).transpose(1, 2)  # [B, T, D]
        y = y_all[:, :: self.stride, :]
        out_valid = valid[:, :: self.stride]
        return y, out_valid

    def forward(
        self,
        x: Tensor,
        lengths: Tensor,
        causal: bool = False,
        frame_valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, t, _ = x.shape
        len_valid = torch.arange(t, device=x.device)[None, :] < lengths[:, None]
        valid = (len_valid & frame_valid.bool()) if frame_valid is not None else len_valid
        y, out_valid = self._downsample_full(x, valid, causal=causal)
        pad = ~out_valid
        y = y + _sinusoid_offset(y.shape[1], self.d_model, 0, y.device, y.dtype)
        for layer in self.layers:
            y = layer(y, pad, causal=causal, max_context=self.max_cache_len if causal else None)
        return y, pad

    def forward_chunk(
        self,
        x_chunk: Tensor,
        valid_mask_chunk: Tensor,
        state: StreamingState | None = None,
        timestamps: Tensor | None = None,
        is_final: bool = False,
    ) -> tuple[Tensor, StreamingState, Tensor]:
        """Stateful causal chunk inference matching forward(..., causal=True) exactly."""
        st = StreamingState() if state is None else state
        b, tc, d = x_chunk.shape
        if tc == 0:
            empty_y = x_chunk.new_zeros((b, 0, self.d_model))
            empty_m = valid_mask_chunk.new_zeros((b, 0), dtype=torch.bool)
            return empty_y, st, empty_m

        xc = x_chunk.masked_fill((~valid_mask_chunk).unsqueeze(-1), 0.0).transpose(1, 2)  # [B, D, Tc]
        if st.down_hist is not None:
            x_cat = torch.cat([st.down_hist, xc], dim=2)
        else:
            x_cat = F.pad(xc, (self.down_kernel - 1, 0))
        y_all = self.downsample(x_cat).transpose(1, 2)  # [B, Tc, D]

        # Exact stride phase tracking across chunk boundaries!
        idx = torch.arange(st.stride_rem, tc, self.stride, device=x_chunk.device)
        next_rem = (self.stride - ((tc - st.stride_rem) % self.stride)) % self.stride if tc > st.stride_rem else (st.stride_rem - tc)
        if len(idx) == 0:
            new_down_hist = x_cat[:, :, -(self.down_kernel - 1):].detach()
            new_st = StreamingState(
                down_hist=new_down_hist, stride_rem=next_rem, pos_offset=st.pos_offset,
                last_timestamp=timestamps[:, -1].detach() if timestamps is not None else st.last_timestamp,
                kv_caches=st.kv_caches, conv_caches=st.conv_caches,
            )
            return x_chunk.new_zeros((b, 0, self.d_model)), new_st, valid_mask_chunk.new_zeros((b, 0), dtype=torch.bool)

        y = y_all[:, idx, :]
        out_valid = valid_mask_chunk[:, idx]
        y = y + _sinusoid_offset(y.shape[1], self.d_model, st.pos_offset, y.device, y.dtype)

        new_kv: list[tuple[Tensor, Tensor, Tensor]] = []
        new_cc: list[Tensor] = []
        for li, layer in enumerate(self.layers):
            kv_i = st.kv_caches[li] if li < len(st.kv_caches) else None
            cc_i = st.conv_caches[li] if li < len(st.conv_caches) else None
            y, kv_o, cc_o = layer.forward_chunk(y, out_valid, kv_i, cc_i, max_cache_len=self.max_cache_len)
            new_kv.append(kv_o)
            new_cc.append(cc_o)

        new_st = StreamingState(
            down_hist=x_cat[:, :, -(self.down_kernel - 1):].detach(),
            stride_rem=0 if is_final else next_rem,
            pos_offset=st.pos_offset + int(y.shape[1]),
            last_timestamp=timestamps[:, -1].detach() if timestamps is not None else st.last_timestamp,
            kv_caches=new_kv,
            conv_caches=new_cc,
        )
        return y, new_st, out_valid


class LongSequenceWindowAggregator(nn.Module):
    """Processes sequences of arbitrary length (up to 2,370+ frames) with overlapping windows.

    Preserves every original frame without silent tail truncation and averages overlapping encodings.
    """

    def __init__(self, encoder: TemporalConformerEncoder, window_frames: int = 256, overlap_frames: int = 64) -> None:
        super().__init__()
        if overlap_frames >= window_frames:
            raise ValueError("overlap_frames must be smaller than window_frames")
        self.encoder = encoder
        self.window_frames = window_frames
        self.overlap_frames = overlap_frames

    def forward(
        self,
        x: Tensor,
        lengths: Tensor,
        causal: bool = False,
        frame_valid: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        b, t, d = x.shape
        if t <= self.window_frames:
            return self.encoder(x, lengths, causal=causal, frame_valid=frame_valid)

        step = self.window_frames - self.overlap_frames
        stride = self.encoder.stride
        t_out = (t + stride - 1) // stride
        acc = x.new_zeros((b, t_out, d))
        cnt = x.new_zeros((b, t_out, 1))
        val_acc = torch.zeros((b, t_out), device=x.device, dtype=torch.bool)

        for start in range(0, t, step):
            end = min(t, start + self.window_frames)
            sub_x = x[:, start:end]
            sub_l = (lengths - start).clamp(min=0, max=end - start)
            sub_v = frame_valid[:, start:end] if frame_valid is not None else None
            mem_w, pad_w = self.encoder(sub_x, sub_l, causal=causal, frame_valid=sub_v)
            o_start = start // stride
            o_end = min(t_out, o_start + mem_w.shape[1])
            seg_len = o_end - o_start
            valid_w = (~pad_w[:, :seg_len]).to(x.dtype).unsqueeze(-1)
            acc[:, o_start:o_end] += mem_w[:, :seg_len] * valid_w
            cnt[:, o_start:o_end] += valid_w
            val_acc[:, o_start:o_end] |= ~pad_w[:, :seg_len]
            if end == t:
                break

        out = acc / cnt.clamp_min(1.0)
        return out, ~val_acc
