"""Unit tests for RMCII architecture, schema isolation, rights lanes, region crops, and streaming."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from islml.rmcii import (
    RMCIIConfig,
    RMCIIModel,
    SCHEMA_GLOSL_543,
    SCHEMA_HOLISTIC_553,
    SCHEMA_LEGACY_INC81,
    require_lane_compatible,
)
from islml.rmcii.datasets import classify_text_quality
from islml.rmcii.schemas import extract_region_crops_553


def test_rights_lane_blocks_noncommercial_in_commercial_clean() -> None:
    with pytest.raises(PermissionError):
        require_lane_compatible(["glosl-isl"], "commercial_clean")
    with pytest.raises(PermissionError):
        require_lane_compatible(["isign"], "commercial_clean")
    require_lane_compatible(["glosl-isl", "include"], "research_noncommercial")
    require_lane_compatible(["include"], "commercial_clean")


def test_text_quality_classifier_flags_ocr_noise() -> None:
    assert classify_text_quality("Page 111") == "weak_auto"
    assert classify_text_quality("12 / 40") == "weak_auto"
    assert classify_text_quality("") == "unusable"
    assert classify_text_quality("One day, Akbar drew a line on the floor.") == "silver_source"


def test_extract_region_crops_553_shapes_and_missing_mask() -> None:
    frame = np.full((240, 320, 3), 120, dtype=np.uint8)
    pose = np.zeros((553, 4), dtype=np.float32)
    # Populate valid pose shoulders/hips and left hand; leave face & right hand absent
    for idx in (11, 12, 13, 14, 15, 16, 23, 24):
        pose[idx] = [0.5, 0.5, 0.0, 0.9]
    pose[511:532, :2] = 0.4
    pose[511:532, 3] = 0.9
    crops, mask = extract_region_crops_553(frame, pose, crop_size=64)
    assert crops.shape == (4, 64, 64, 3)
    assert mask.shape == (4,)
    assert bool(mask[0]) is True and bool(mask[2]) is True
    assert bool(mask[1]) is False and bool(mask[3]) is False


def test_rmcii_forward_all_three_schemas_and_heads() -> None:
    cfg = RMCIIConfig(
        d_model=64, nhead=4, conformer_layers=2, dropout=0.0,
        use_rgb=True, vision_pretrained=False,
        use_decoder=True, decoder_pretrained=False,
        num_isolated_classes=30, num_gloss_classes=20,
    )
    m = RMCIIModel(cfg)
    lens = torch.tensor([12, 8])

    # 1. GloSL 543-pt pose-only
    enc543 = m.encode_sequence(lengths=lens, pose=torch.randn(2, 12, 543, 4), pose_schema=SCHEMA_GLOSL_543)
    assert enc543["memory"].shape == (2, 6, 64)
    heads = m.forward_heads(enc543["memory"], enc543["enc_pad"])
    assert heads["activity_logits"].shape == (2, 6, 4)
    assert heads["boundary_logits"].shape == (2, 6, 3)
    assert heads["spotting_logits"].shape == (2, 6)
    assert heads["isolated_logits"].shape == (2, 30)
    assert heads["gloss_logits"].shape == (2, 6, 21)
    assert heads["fingerspell_logits"].shape == (2, 6, 39)
    assert heads["non_manual_logits"].shape == (2, 6, 8)

    # 2. Canonical 553-pt + RGB
    rgb = torch.randn(2, 12, 3, 56, 56)
    enc553 = m.encode_sequence(
        lengths=lens, pose=torch.randn(2, 12, 553, 4), pose_schema=SCHEMA_HOLISTIC_553, rgb_frames=rgb,
    )
    assert enc553["region_attn"] is not None and torch.isfinite(enc553["grounding_loss"])

    # 3. Legacy INCLUDE 81-pt
    enc81 = m.encode_sequence(lengths=lens, pose=torch.randn(2, 12, 81, 4), pose_schema=SCHEMA_LEGACY_INC81)
    assert enc81["memory"].shape == (2, 6, 64)

    # 4. Schema mismatch must fail loudly
    with pytest.raises(ValueError):
        m.encode_sequence(lengths=lens, pose=torch.randn(2, 12, 81, 4), pose_schema=SCHEMA_HOLISTIC_553)

    # 5. Teacher-forced decoder loss & streaming chunk path
    labels = torch.tensor([[5, 6, 1, -100], [7, 1, -100, -100]])
    tloss = m.forward_translation(enc543["memory"], enc543["enc_pad"], labels)
    assert torch.isfinite(tloss)
    gen = m.generate_translation(enc543["memory"], enc543["enc_pad"], max_new_tokens=6, num_beams=2)
    assert gen.shape[0] == 2

    st = m.forward_streaming_chunk(lengths=lens, pose=torch.randn(2, 12, 543, 4), pose_schema=SCHEMA_GLOSL_543)
    assert st["memory"].shape == (2, 6, 64)
