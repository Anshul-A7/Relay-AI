"""Greedy and beam-search decoding for Pose2TextTransformer (Phase 2 B6)."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from .model import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Pose2TextTransformer


@torch.no_grad()
def greedy_decode(model: Pose2TextTransformer, poses: Tensor, src_lengths: Tensor, max_len: int | None = None) -> list[list[int]]:
    """Batch greedy decoding. Returns token-id lists without BOS/EOS/PAD."""
    model.eval()
    limit = max_len or model.cfg.max_tgt_len
    mem, src_pad = model.encode(poses, src_lengths)
    b = poses.shape[0]
    ys = torch.full((b, 1), BOS_ID, device=poses.device, dtype=torch.long)
    finished = torch.zeros(b, device=poses.device, dtype=torch.bool)
    for _ in range(limit - 1):
        logits = model.decode(ys, mem, src_pad)[:, -1, :]
        logits[:, [PAD_ID, BOS_ID, UNK_ID]] = -1e9
        nxt = logits.argmax(dim=-1)
        nxt = torch.where(finished, torch.full_like(nxt, EOS_ID), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished = finished | (nxt == EOS_ID)
        if bool(finished.all()):
            break
    results: list[list[int]] = []
    for row in ys[:, 1:].tolist():
        clean: list[int] = []
        for tok in row:
            if tok == EOS_ID or tok == PAD_ID:
                break
            clean.append(tok)
        results.append(clean)
    return results


@torch.no_grad()
def beam_decode(
    model: Pose2TextTransformer,
    pose_one: Tensor,
    src_len_one: Tensor,
    beam_size: int = 4,
    max_len: int | None = None,
) -> tuple[list[int], float]:
    """Single-utterance beam search. Returns (token_ids, exp(mean_log_prob))."""
    model.eval()
    limit = max_len or model.cfg.max_tgt_len
    mem, src_pad = model.encode(pose_one, src_len_one)
    live: list[tuple[list[int], float]] = [([BOS_ID], 0.0)]
    done: list[tuple[list[int], float]] = []
    for _ in range(limit - 1):
        tgt = torch.tensor([s for s, _ in live], device=pose_one.device, dtype=torch.long)
        logits = model.decode(tgt, mem.expand(len(live), -1, -1), src_pad.expand(len(live), -1))[:, -1, :]
        logits[:, [PAD_ID, BOS_ID, UNK_ID]] = -1e9
        logp = logits.float().log_softmax(dim=-1)
        top_lp, top_id = logp.topk(min(beam_size, logits.shape[-1]), dim=-1)
        cands = sorted(
            ((seq + [int(top_id[i, k])], sc + float(top_lp[i, k])) for i, (seq, sc) in enumerate(live) for k in range(top_id.shape[1])),
            key=lambda c: c[1],
            reverse=True,
        )
        live = []
        for seq, sc in cands:
            if seq[-1] == EOS_ID:
                done.append((seq, sc / max(len(seq) - 1, 1)))
            else:
                live.append((seq, sc))
            if len(live) == beam_size:
                break
        if len(done) >= beam_size or not live:
            break
    if not done:
        done = [(seq, sc / max(len(seq) - 1, 1)) for seq, sc in live]
    best_seq, mean_lp = max(done, key=lambda c: c[1])
    return [t for t in best_seq[1:] if t not in (EOS_ID, PAD_ID)], float(math.exp(mean_lp))
