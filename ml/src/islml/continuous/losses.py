"""Losses for continuous pose-to-text translation (Phase 2 B6)."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import PAD_ID


def pose2text_loss(
    logits: Tensor,
    tgt_out: Tensor,
    label_smoothing: float = 0.1,
    gloss_logits: Tensor | None = None,
    gloss_targets: list[list[int]] | None = None,
    src_pad: Tensor | None = None,
    ctc_weight: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    """Primary autoregressive cross-entropy; optional masked CTC strictly for rows with real gloss."""
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        tgt_out.reshape(-1),
        ignore_index=PAD_ID,
        label_smoothing=label_smoothing,
    )
    total = ce
    stats = {"ce": float(ce.detach()), "ctc": 0.0}

    if ctc_weight > 0.0 and gloss_logits is not None and gloss_targets is not None and src_pad is not None:
        lengths = (~src_pad).sum(dim=1)
        valid_rows = [i for i, seq in enumerate(gloss_targets) if seq and len(seq) <= int(lengths[i])]
        if valid_rows:
            logp = gloss_logits[valid_rows].float().log_softmax(-1).transpose(0, 1)
            flat_t = torch.tensor([g for i in valid_rows for g in gloss_targets[i]], device=logits.device, dtype=torch.long)
            t_lens = torch.tensor([len(gloss_targets[i]) for i in valid_rows], device=logits.device, dtype=torch.long)
            ctc = F.ctc_loss(logp, flat_t, lengths[valid_rows], t_lens, blank=0, zero_infinity=True)
            total = total + ctc_weight * ctc
            stats["ctc"] = float(ctc.detach())
    return total, stats
