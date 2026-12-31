"""Continuous multi-cue sign model, trained from random initialisation.

body RGB, left/right hand RGB, face RGB, keypoints -> per-stream encoders -> cross-cue fusion
-> Conformer -> (CTC gloss head, isolated-sign head, English Transformer decoder)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .features import KP_DIM, STREAMS

PAD, BOS, EOS, UNK = 0, 1, 2, 3


@dataclass(frozen=True)
class ModelConfig:
    name: str = "base"
    body_size: int = 160
    part_size: int = 112
    width: int = 48
    blocks: tuple[int, int, int, int] = (2, 2, 2, 2)
    dim: int = 384
    heads: int = 6
    conformer_layers: int = 8
    decoder_layers: int = 4
    fusion_layers: int = 2
    dropout: float = 0.1
    max_text_len: int = 64
    num_glosses: int = 0
    vocab_size: int = 0
    grad_checkpoint: bool = True
    video: bool = True  # False: landmark-only encoder, small enough for a 4 GB laptop GPU

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        return cls(**{**data, "blocks": tuple(data["blocks"])})


PRESETS: dict[str, dict] = {
    "tiny": dict(name="tiny", body_size=64, part_size=48, width=8, blocks=(1, 1, 1, 1), dim=64, heads=4,
                 conformer_layers=2, decoder_layers=1, fusion_layers=1, grad_checkpoint=False),
    "lite": dict(name="lite", video=False, body_size=8, part_size=8, dim=256, heads=4, conformer_layers=6,
                 decoder_layers=0, fusion_layers=0, dropout=0.2, grad_checkpoint=False),
    "base": dict(name="base"),
    "large": dict(name="large", body_size=224, width=64, blocks=(3, 4, 6, 3), dim=768, heads=12,
                  conformer_layers=14, decoder_layers=6, fusion_layers=3),
}


def preset(name: str, num_glosses: int, vocab_size: int) -> ModelConfig:
    return ModelConfig(**PRESETS[name], num_glosses=num_glosses, vocab_size=vocab_size)


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(min(8, channels), channels)


class ResBlock(nn.Module):
    """Spatial residual block plus a depthwise temporal convolution ((2+1)D)."""

    def __init__(self, cin: int, cout: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = _norm(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = _norm(cout)
        self.temporal = nn.Conv1d(cout, cout, 3, 1, 1, groups=cout, bias=False)
        nn.init.dirac_(self.temporal.weight, groups=cout)
        self.skip = (nn.Identity() if stride == 1 and cin == cout
                     else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), _norm(cout)))

    def forward(self, x: Tensor, t: int) -> Tensor:
        y = F.silu(self.n1(self.conv1(x)))
        y = F.silu(self.n2(self.conv2(y)) + self.skip(x))
        n, c, h, w = y.shape
        b = n // t
        z = y.reshape(b, t, c, h, w).permute(0, 3, 4, 2, 1).reshape(b * h * w, c, t)
        return self.temporal(z).reshape(b, h, w, c, t).permute(0, 4, 3, 1, 2).reshape(n, c, h, w)


class VisualEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        w = cfg.width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 5, 2, 2, bias=False), _norm(w), nn.SiLU())
        layers: list[nn.Module] = []
        cin = w
        for stage, count in enumerate(cfg.blocks):
            cout = w * 2**stage
            for i in range(count):
                layers.append(ResBlock(cin, cout, 2 if i == 0 else 1))
                cin = cout
        self.layers = nn.ModuleList(layers)
        self.proj = nn.Sequential(nn.Linear(cin * 5, cfg.dim), nn.LayerNorm(cfg.dim))
        self.use_checkpoint = cfg.grad_checkpoint

    def forward(self, video: Tensor) -> Tensor:
        """video (B,T,3,H,W) in [-1,1] -> (B,T,D)."""
        b, t = video.shape[:2]
        x = self.stem(video.flatten(0, 1))
        for layer in self.layers:
            if self.use_checkpoint and self.training:
                x = checkpoint(layer, x, t, use_reentrant=False)
            else:
                x = layer(x, t)
        # global + 2x2 quadrant pooling keeps coarse position
        pooled = torch.cat([F.adaptive_avg_pool2d(x, 1).flatten(1), F.adaptive_avg_pool2d(x, 2).flatten(1)], 1)
        return self.proj(pooled).reshape(b, t, -1)


def sinusoid(length: int, dim: int, device: torch.device) -> Tensor:
    pos = torch.arange(length, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
    out = torch.zeros(length, dim, device=device)
    out[:, 0::2] = torch.sin(pos * div)
    out[:, 1::2] = torch.cos(pos * div)
    return out


class ConformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        def ff() -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 4), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(dim * 4, dim), nn.Dropout(dropout))
        self.ff1, self.ff2 = ff(), ff()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.conv_norm = nn.LayerNorm(dim)
        self.pointwise1 = nn.Conv1d(dim, dim * 2, 1)
        self.depthwise = nn.Conv1d(dim, dim, 15, padding=7, groups=dim)
        self.mid_norm = nn.LayerNorm(dim)
        self.pointwise2 = nn.Conv1d(dim, dim, 1)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, pad: Tensor) -> Tensor:
        x = x + 0.5 * self.ff1(x)
        q = self.attn_norm(x)
        x = x + self.attn(q, q, q, key_padding_mask=pad, need_weights=False)[0]
        c = F.glu(self.pointwise1(self.conv_norm(x).masked_fill(pad[..., None], 0).transpose(1, 2)), dim=1)
        c = F.silu(self.mid_norm(self.depthwise(c).transpose(1, 2))).transpose(1, 2)
        x = x + self.pointwise2(c).transpose(1, 2)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


class SignModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        if cfg.num_glosses < 1:
            raise ValueError("num_glosses must be >= 1")
        self.cfg = cfg
        d = cfg.dim
        # position, frame-to-frame velocity, and which cues were detected
        self.kp_in = nn.Sequential(nn.Linear(KP_DIM * 2 + len(STREAMS), d), nn.LayerNorm(d), nn.SiLU())
        self.kp_temporal = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.SiLU(), nn.Conv1d(d, d, 5, padding=2))
        if cfg.video:
            self.body = VisualEncoder(cfg)
            self.hand = VisualEncoder(cfg)  # shared by both hands; stream embedding says which
            self.face = VisualEncoder(cfg)
            self.stream_embed = nn.Parameter(torch.randn(len(STREAMS), d) * 0.02)
            self.missing = nn.Parameter(torch.randn(len(STREAMS), d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, cfg.heads, d * 2, cfg.dropout, "gelu",
                                               batch_first=True, norm_first=True)
            self.fusion = nn.TransformerEncoder(layer, cfg.fusion_layers, enable_nested_tensor=False)
            self.gate = nn.Linear(d, 1)
        self.downsample = nn.Conv1d(d, d, 3, stride=2, padding=1)
        self.temporal = nn.ModuleList(
            ConformerBlock(d, cfg.heads, cfg.dropout) for _ in range(cfg.conformer_layers))
        self.ctc_head = nn.Linear(d, cfg.num_glosses + 1)  # index 0 = blank
        self.cls_attn = nn.Linear(d, 1)
        self.cls_head = nn.Linear(d, cfg.num_glosses)
        self.kp_recon = nn.Linear(d, KP_DIM * 2)  # self-supervised pretraining target
        self.decoder: nn.TransformerDecoder | None = None
        if cfg.vocab_size:
            self.token_embed = nn.Embedding(cfg.vocab_size, d, padding_idx=PAD)
            nn.init.normal_(self.token_embed.weight, std=d**-0.5)
            dec = nn.TransformerDecoderLayer(d, cfg.heads, d * 4, cfg.dropout, "gelu",
                                             batch_first=True, norm_first=True)
            self.decoder = nn.TransformerDecoder(dec, cfg.decoder_layers, nn.LayerNorm(d))

    def encode(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """batch: videos (B,T,H,W,3) uint8, keypoints (B,T,P,4), mask (B,T,5), lengths (B,).
        Returns memory (B,ceil(T/2),D) and its padding mask (True = padding)."""
        def video(name: str) -> Tensor:
            return batch[name].permute(0, 1, 4, 2, 3).float().div(127.5).sub(1)

        points = batch["keypoints"].float().flatten(2)
        velocity = torch.zeros_like(points)
        velocity[:, 1:] = points[:, 1:] - points[:, :-1]
        present = batch["mask"].bool()
        kp = self.kp_in(torch.cat([points, velocity, present.float()], -1))
        kp = kp + self.kp_temporal(kp.transpose(1, 2)).transpose(1, 2)
        if self.cfg.video:
            streams = torch.stack([
                self.body(video("body")), self.hand(video("left_hand")), self.hand(video("right_hand")),
                self.face(video("face")), kp,
            ], dim=2)
            b, t, n, d = streams.shape
            tokens = torch.where(present[..., None], streams, self.missing) + self.stream_embed
            tokens = self.fusion(tokens.reshape(b * t, n, d)).reshape(b, t, n, d)
            score = self.gate(tokens).squeeze(-1)
            fused = (tokens * score.softmax(-1)[..., None]).sum(2)
        else:
            fused = kp
        d = self.cfg.dim
        x = self.downsample(fused.transpose(1, 2)).transpose(1, 2)
        lengths = (batch["lengths"] + 1) // 2
        pad = torch.arange(x.shape[1], device=x.device)[None] >= lengths[:, None]
        x = x + sinusoid(x.shape[1], d, x.device)
        for block in self.temporal:
            x = block(x, pad)
        return x, pad

    def classify(self, memory: Tensor, pad: Tensor) -> Tensor:
        weights = self.cls_attn(memory).squeeze(-1).masked_fill(pad, -1e4).softmax(-1)
        return self.cls_head((memory * weights[..., None]).sum(1))

    def decode(self, tokens: Tensor, memory: Tensor, pad: Tensor) -> Tensor:
        if self.decoder is None:
            raise RuntimeError("this model was built without a translation decoder")
        n, d = tokens.shape[1], self.cfg.dim
        x = self.token_embed(tokens) * math.sqrt(d) + sinusoid(n, d, tokens.device)
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens.device), 1)
        y = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == PAD,
                         memory_key_padding_mask=pad)
        return y @ self.token_embed.weight.T

    @torch.no_grad()
    def beam_search(self, memory: Tensor, pad: Tensor, beam: int = 4) -> tuple[list[int], float]:
        """Single utterance. Returns token ids (no BOS/EOS) and exp(mean log-probability)."""
        live: list[tuple[list[int], float]] = [([BOS], 0.0)]
        done: list[tuple[list[int], float]] = []
        for _ in range(self.cfg.max_text_len - 1):
            tokens = torch.tensor([seq for seq, _ in live], device=memory.device)
            logits = self.decode(tokens, memory.expand(len(live), -1, -1), pad.expand(len(live), -1))[:, -1]
            logits[:, [PAD, BOS, UNK]] = -1e9
            logp = logits.float().log_softmax(-1)
            top_lp, top_id = logp.topk(beam, -1)
            candidates = sorted(
                ((seq + [int(top_id[i, k])], score + float(top_lp[i, k]))
                 for i, (seq, score) in enumerate(live) for k in range(beam)),
                key=lambda c: c[1], reverse=True)
            live = []
            for seq, score in candidates:
                if seq[-1] == EOS:
                    done.append((seq, score / (len(seq) - 1)))
                else:
                    live.append((seq, score))
                if len(live) == beam:
                    break
            if len(done) >= beam or not live:
                break
        done += [(seq, score / max(len(seq) - 1, 1)) for seq, score in live] if not done else []
        seq, mean_lp = max(done, key=lambda c: c[1])
        return [t for t in seq[1:] if t != EOS], math.exp(mean_lp)


def ctc_greedy(logits: Tensor, temperature: float = 1.0) -> tuple[list[int], float]:
    """logits (T, C). Returns gloss indices (0-based, blank removed) and geometric-mean peak probability."""
    probs = (logits.float() / temperature).softmax(-1)
    best_p, best = probs.max(-1)
    out: list[int] = []
    peaks: list[float] = []
    previous = 0
    for p, i in zip(best_p.tolist(), best.tolist(), strict=True):
        if i and i != previous:
            out.append(i - 1)
            peaks.append(p)
        elif i and peaks:
            peaks[-1] = max(peaks[-1], p)
        previous = i
    confidence = math.exp(sum(math.log(max(p, 1e-9)) for p in peaks) / len(peaks)) if peaks else 0.0
    return out, confidence


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
