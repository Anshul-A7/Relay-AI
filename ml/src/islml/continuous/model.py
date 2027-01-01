"""Compact pose-only sequence-to-text Transformer (Phase 2 B6).

Accepts GloSL-style continuous pose tensors [B, T, V, C] (default V=69 for unisign69,
or V=543 for full MediaPipe Holistic), encodes temporally with length-aware downsampling,
and decodes English subword tokens autoregressively via a causal Transformer decoder.
Auxiliary CTC gloss head is strictly optional and masked to rows with real gloss targets.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


@dataclass(frozen=True)
class Pose2TextConfig:
    name: str = "pose2text_compact_v1"
    num_points: int = 69       # GloSL unisign69 default (never invent landmark indices)
    in_channels: int = 4       # x, y, z, confidence/mask
    d_model: int = 256
    nhead: int = 4
    num_encoder_layers: int = 4
    num_decoder_layers: int = 3
    dim_feedforward: int = 1024
    dropout: float = 0.15
    vocab_size: int = 4096
    max_src_len: int = 1024
    max_tgt_len: int = 96
    downsample_stride: int = 2
    num_glosses: int = 0       # 0 = omit gloss head (e.g. GloSL ISL has empty gloss)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _sinusoidal_pe(length: int, dim: int, device: torch.device) -> Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class Pose2TextTransformer(nn.Module):
    def __init__(self, cfg: Pose2TextConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_dim = cfg.num_points * cfg.in_channels
        self.pose_proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.downsample = nn.Conv1d(
            cfg.d_model,
            cfg.d_model,
            kernel_size=3,
            stride=cfg.downsample_stride,
            padding=1,
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, cfg.num_encoder_layers, nn.LayerNorm(cfg.d_model), enable_nested_tensor=False)

        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, cfg.num_decoder_layers, nn.LayerNorm(cfg.d_model))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight  # weight tying

        self.gloss_head: nn.Linear | None = (
            nn.Linear(cfg.d_model, cfg.num_glosses + 1) if cfg.num_glosses > 0 else None
        )

    def encode(self, poses: Tensor, src_lengths: Tensor) -> tuple[Tensor, Tensor]:
        """poses: [B, T, V, C], src_lengths: [B] -> memory: [B, T', D], src_pad: [B, T'] (True=pad)."""
        b, t, v, c = poses.shape
        x = self.pose_proj(poses.reshape(b, t, v * c))
        x = self.downsample(x.transpose(1, 2)).transpose(1, 2)
        stride = self.cfg.downsample_stride
        enc_lens = (src_lengths + stride - 1) // stride
        t_enc = x.shape[1]
        src_pad = torch.arange(t_enc, device=x.device)[None, :] >= enc_lens[:, None]
        x = x + _sinusoidal_pe(t_enc, self.cfg.d_model, x.device)
        mem = self.encoder(x, src_key_padding_mask=src_pad)
        return mem, src_pad

    def decode(self, tgt_tokens: Tensor, memory: Tensor, src_pad: Tensor) -> Tensor:
        """Teacher-forced causal decoding. tgt_tokens: [B, L] -> logits: [B, L, vocab]."""
        n = tgt_tokens.shape[1]
        x = self.token_embed(tgt_tokens) * math.sqrt(self.cfg.d_model)
        x = x + _sinusoidal_pe(n, self.cfg.d_model, x.device)
        causal = torch.triu(torch.ones(n, n, device=x.device, dtype=torch.bool), diagonal=1)
        tgt_pad = tgt_tokens == PAD_ID
        y = self.decoder(
            x,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.lm_head(y)

    def forward(self, poses: Tensor, src_lengths: Tensor, tgt_in: Tensor) -> dict[str, Tensor | None]:
        mem, src_pad = self.encode(poses, src_lengths)
        logits = self.decode(tgt_in, mem, src_pad)
        gloss_logits = self.gloss_head(mem) if self.gloss_head is not None else None
        return {"logits": logits, "gloss_logits": gloss_logits, "src_pad": src_pad}
