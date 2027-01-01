"""Continuous pose-to-English neural translation modules (Phase 2 B6).

Pure sequence-to-text architecture (NO phrase-book lookup, NO deterministic word joining).
"""
from .decoding import beam_decode, greedy_decode
from .losses import pose2text_loss
from .model import Pose2TextConfig, Pose2TextTransformer

__all__ = [
    "Pose2TextConfig",
    "Pose2TextTransformer",
    "pose2text_loss",
    "greedy_decode",
    "beam_decode",
]
