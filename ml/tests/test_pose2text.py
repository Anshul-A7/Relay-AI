"""Tests for continuous Pose2TextTransformer shapes, masked losses, and greedy/beam decoding (Phase 2 B6)."""
from __future__ import annotations

import torch

from islml.continuous import Pose2TextConfig, Pose2TextTransformer, beam_decode, greedy_decode, pose2text_loss


def test_pose2text_shapes_and_loss_without_gloss() -> None:
    cfg = Pose2TextConfig(num_points=69, in_channels=4, d_model=64, nhead=4, num_encoder_layers=2,
                          num_decoder_layers=2, dim_feedforward=128, vocab_size=128, max_tgt_len=16, num_glosses=0)
    m = Pose2TextTransformer(cfg)
    poses = torch.randn(3, 40, 69, 4)
    lens = torch.tensor([40, 28, 19])
    tgt_in = torch.tensor([[1, 5, 6, 7, 0], [1, 8, 9, 0, 0], [1, 4, 0, 0, 0]])
    tgt_out = torch.tensor([[5, 6, 7, 2, 0], [8, 9, 2, 0, 0], [4, 2, 0, 0, 0]])
    out = m(poses, lens, tgt_in)
    assert out["logits"].shape == (3, 5, 128)
    assert out["gloss_logits"] is None
    loss, stats = pose2text_loss(out["logits"], tgt_out)
    assert torch.isfinite(loss) and stats["ctc"] == 0.0
    loss.backward()


def test_pose2text_masked_ctc_only_when_gloss_exists() -> None:
    cfg = Pose2TextConfig(num_points=69, in_channels=4, d_model=64, nhead=4, num_encoder_layers=1,
                          num_decoder_layers=1, dim_feedforward=128, vocab_size=64, max_tgt_len=12, num_glosses=20)
    m = Pose2TextTransformer(cfg)
    poses = torch.randn(2, 30, 69, 4)
    lens = torch.tensor([30, 20])
    tgt_in = torch.tensor([[1, 5, 6], [1, 7, 0]])
    tgt_out = torch.tensor([[5, 6, 2], [7, 2, 0]])
    out = m(poses, lens, tgt_in)
    # Only row 0 has genuine gloss; row 1 is empty and must be masked out safely
    loss, stats = pose2text_loss(
        out["logits"], tgt_out,
        gloss_logits=out["gloss_logits"],
        gloss_targets=[[2, 5], []],
        src_pad=out["src_pad"],
        ctc_weight=0.2,
    )
    assert torch.isfinite(loss) and stats["ctc"] > 0.0


def test_pose2text_greedy_and_beam_decode() -> None:
    cfg = Pose2TextConfig(num_points=69, in_channels=4, d_model=32, nhead=4, num_encoder_layers=1,
                          num_decoder_layers=1, dim_feedforward=64, vocab_size=32, max_tgt_len=8)
    m = Pose2TextTransformer(cfg)
    poses = torch.randn(2, 20, 69, 4)
    lens = torch.tensor([20, 12])
    g = greedy_decode(m, poses, lens)
    assert len(g) == 2 and all(len(seq) <= 7 for seq in g)
    b, prob = beam_decode(m, poses[:1], lens[:1], beam_size=3)
    assert len(b) <= 7 and 0.0 <= prob <= 1.0
