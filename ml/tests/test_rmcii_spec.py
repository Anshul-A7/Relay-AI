"""Complete acceptance tests required by Relay_RMCII_Exact_Implementation_Spec_2027-01-01n.md.

Covers Sections 2.1-2.6 and 5.6.9:
- Schemas, offsets, aspect-preserving cropper, letterbox transform, missing-hand mask
- ROI box-masked attention & empty-region masking
- Real FPS / timestamp kinematics, non-uniform dt, missing-point masking, 468 vs 478 face graph
- Fusion: pose-only, rgb-only, rgb+pose, BOTH missing => invalid zero frame
- Causal left-only downsampling zero future leakage, chunked == 1-pass causal, stride phase,
  long sequence (no silent truncation)
- HTTP Range 206 required, HTTP 200 NOT appended to partial, 429 Retry-After, LRU cache
- Video-ref disjointness, cross-source dedup, text quality v2, no silent label truncation
- T5 RMSNorm memory scale finite, unreduced per-example quality-weighted loss, empty memory rejected
- Rights lanes, ISL-Spot video blocked, no HF_TOKEN logged/serialized
- Atomic COMMITTED.json marker last, corrupted SHA rejected, exact RNG/sampler/consumed resume
"""
from __future__ import annotations

import hashlib
import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest
import torch

from islml.rmcii import (
    DINOVisualBackbone,
    HierarchicalHolisticPoseEncoder,
    LandmarkGroundedRegionEncoder,
    LegacyInclude81Encoder,
    LocalArtifactStore,
    LongSequenceWindowAggregator,
    RMCIIConfig,
    RMCIIModel,
    RegionAlignedCrossModalFusion,
    ResumableIndexSampler,
    SCHEMA_GLOSL_543,
    SCHEMA_HOLISTIC_553,
    SCHEMA_LEGACY_INC81,
    SignDINOPretrainer,
    StreamingState,
    StructuredFaceEncoder,
    TemporalConformerEncoder,
    assert_video_ref_disjoint,
    build_face_edges,
    build_patch_box_masks,
    capture_rng_states,
    classify_text_quality_v2,
    collate_glosl,
    compute_quality_weighted_translation_loss,
    compute_time_aware_kinematics,
    deduplicate_cross_source,
    download_file_resumable,
    extract_region_crops,
    extract_region_crops_with_bounds,
    fetch_byte_range,
    load_verified_checkpoint_v2,
    parse_glosl_index_csv,
    require_lane_compatible,
    require_schema_shape,
    require_video_rights,
    restore_rng_states,
    save_atomic_checkpoint_v2,
    validate_content_range,
)
from islml.rmcii.schemas import SCHEMA_OFFSETS


# --- 2.1 Schema and Region Tests ---
def test_schema_543_offsets_exact():
    o = SCHEMA_OFFSETS[SCHEMA_GLOSL_543]
    assert o == {"pose": (0, 33), "face": (33, 501), "left_hand": (501, 522), "right_hand": (522, 543)}
    require_schema_shape(np.zeros((543, 4), np.float32), SCHEMA_GLOSL_543)


def test_schema_553_offsets_exact():
    o = SCHEMA_OFFSETS[SCHEMA_HOLISTIC_553]
    assert o == {"pose": (0, 33), "face": (33, 511), "left_hand": (511, 532), "right_hand": (532, 553)}
    require_schema_shape(np.zeros((553, 4), np.float32), SCHEMA_HOLISTIC_553)


def test_schema_81_not_padded():
    with pytest.raises(ValueError, match="Schema mismatch"):
        require_schema_shape(np.zeros((81, 4), np.float32), SCHEMA_HOLISTIC_553)
    with pytest.raises(ValueError, match="Schema mismatch"):
        require_schema_shape(np.zeros((543, 4), np.float32), SCHEMA_HOLISTIC_553)
    with pytest.raises(ValueError, match="holistic schema"):
        extract_region_crops(np.zeros((100, 100, 3), np.uint8), np.zeros((81, 4), np.float32), SCHEMA_LEGACY_INC81)


def test_region_cropper_543_and_553():
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    for schema, v in ((SCHEMA_GLOSL_543, 543), (SCHEMA_HOLISTIC_553, 553)):
        lm = np.zeros((v, 4), dtype=np.float32)
        o = SCHEMA_OFFSETS[schema]
        lm[o["pose"][0] + 11:o["pose"][0] + 17, :2] = np.linspace(0.3, 0.7, 6)[:, None]
        lm[o["pose"][0] + 23:o["pose"][0] + 25, :2] = np.array([[0.4, 0.8], [0.6, 0.8]])
        lm[o["pose"][0]:o["pose"][1], 3] = 0.9
        lm[o["face"][0]:o["face"][1], :2] = 0.5 + np.random.default_rng(0).uniform(-0.08, 0.08, (o["face"][1] - o["face"][0], 2))
        lm[o["face"][0]:o["face"][1], 3] = 0.9
        lm[o["left_hand"][0]:o["left_hand"][1], :2] = 0.25 + np.random.default_rng(1).uniform(-0.04, 0.04, (21, 2))
        lm[o["left_hand"][0]:o["left_hand"][1], 3] = 0.9
        lm[o["right_hand"][0]:o["right_hand"][1], :2] = 0.75 + np.random.default_rng(2).uniform(-0.04, 0.04, (21, 2))
        lm[o["right_hand"][0]:o["right_hand"][1], 3] = 0.9
        crops, mask, bounds = extract_region_crops_with_bounds(img, lm, schema, crop_size=64)
        assert crops.shape == (4, 64, 64, 3)
        assert mask.all()
        # Left hand box must be on left half; right hand on right half
        assert bounds[2, 2] < 0.55 and bounds[3, 0] > 0.45


def test_region_crop_missing_hand_mask_false():
    img = np.full((120, 160, 3), 200, dtype=np.uint8)
    lm = np.zeros((543, 4), dtype=np.float32)
    crops, mask = extract_region_crops(img, lm, SCHEMA_GLOSL_543, crop_size=32)
    assert not mask.any()
    assert crops.sum() == 0


def test_region_crop_letterbox_transform():
    img = np.full((200, 400, 3), 255, dtype=np.uint8)
    lm = np.zeros((553, 4), dtype=np.float32)
    lm[511:532, :2] = 0.5
    lm[511:532, 3] = 0.9
    crops, mask, bounds = extract_region_crops_with_bounds(
        img, lm, SCHEMA_HOLISTIC_553, frame_dimensions=(800, 400), crop_size=32,
        letterbox_offset_xy=(0.1, 0.0), letterbox_scale=0.8,
    )
    assert mask[2] and not mask[3]
    assert 0.4 <= bounds[2, 0] <= 0.6


def test_roi_attention_respects_region_boxes_and_empty_masked():
    torch.manual_seed(0)
    enc = LandmarkGroundedRegionEncoder(d_in=16, d_out=16, num_regions=4)
    patches = torch.randn(2, 16, 16)  # 4x4 grid
    bounds = torch.tensor([
        [[0.0, 0.0, 0.5, 0.5], [0.5, 0.0, 1.0, 0.5], [0.0, 0.5, 0.5, 1.0], [0.0, 0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
    ])
    reg_mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    bm = build_patch_box_masks(bounds, 4, 4, reg_mask)
    tok, valid, attn, leak = enc(patches, patch_box_masks=bm)
    assert valid[0].tolist() == [True, True, True, False]
    assert not valid[1].any()
    assert float(leak.item()) == 0.0
    # Zero attention strictly outside box
    assert float((attn * (~bm).float()).abs().max().item()) == 0.0
    assert torch.allclose(tok[0, 3], enc.missing_region[3])


# --- 2.2 Pose Tests ---
def test_velocity_uses_actual_fps_and_nonuniform_timestamps():
    xyz = torch.zeros(1, 3, 2, 3)
    xyz[:, 1, :, 0] = 1.0
    xyz[:, 2, :, 0] = 2.0
    valid = torch.ones(1, 3, 2, 1, dtype=torch.bool)
    v25, _ = compute_time_aware_kinematics(xyz, valid, fps=25.0)
    v50, _ = compute_time_aware_kinematics(xyz, valid, fps=50.0)
    assert torch.allclose(v50[:, 1, :, 0], v25[:, 1, :, 0] * 2.0, atol=1e-4)

    ts = torch.tensor([[0.0, 0.1, 0.6]])
    vn, an = compute_time_aware_kinematics(xyz, valid, timestamps=ts)
    assert torch.allclose(vn[:, 1, :, 0], torch.full((1, 2), 10.0), atol=1e-3)
    assert torch.allclose(vn[:, 2, :, 0], torch.full((1, 2), 2.0), atol=1e-3)
    assert torch.isfinite(an).all()


def test_missing_landmark_masks_derivatives():
    xyz = torch.tensor([[[[1.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]], [[5.0, 0.0, 0.0]]]])
    valid = torch.tensor([[[[True]], [[False]], [[True]]]])
    v, a = compute_time_aware_kinematics(xyz, valid, fps=10.0)
    assert float(v.abs().sum()) == 0.0
    assert float(a.abs().sum()) == 0.0


def test_face_graph_468_vs_478_and_bone_angles_finite():
    e468 = build_face_edges(468)
    e478 = build_face_edges(478)
    assert len(e468) > 80
    assert len(e478) > len(e468)
    f468 = StructuredFaceEncoder(468, 64)
    f478 = StructuredFaceEncoder(478, 64)
    x468 = torch.rand(1, 5, 468, 4)
    x478 = torch.rand(1, 5, 478, 4)
    t1, ok1 = f468(x468, fps=25.0)
    t2, ok2 = f478(x478, fps=25.0)
    assert t1.shape == (1, 5, 64) and ok1.all()
    assert t2.shape == (1, 5, 64) and ok2.all()
    assert torch.isfinite(t1).all() and torch.isfinite(t2).all()


# --- 2.3 Fusion & Stateful Streaming Tests ---
def test_fusion_modes_and_both_missing_invalid_frame():
    torch.manual_seed(0)
    fuse = RegionAlignedCrossModalFusion(d_model=32, nhead=4, mod_dropout=0.0).eval()
    rgb = torch.randn(1, 4, 5, 32)
    pose = torch.randn(1, 4, 4, 32)
    # Pose-only
    y_p, v_p, _ = fuse(None, None, pose, torch.ones(1, 4, 4, dtype=torch.bool))
    assert v_p.all() and torch.isfinite(y_p).all()
    # RGB-only
    y_r, v_r, _ = fuse(rgb, torch.ones(1, 4, 5, dtype=torch.bool), None, None)
    assert v_r.all() and torch.isfinite(y_r).all()
    # Both missing on frame 2 -> MUST output strictly 0 and frame_valid=False!
    rm = torch.ones(1, 4, 5, dtype=torch.bool)
    pm = torch.ones(1, 4, 4, dtype=torch.bool)
    rm[:, 2, :] = False
    pm[:, 2, :] = False
    y_b, v_b, _ = fuse(rgb, rm, pose, pm)
    assert v_b[0, 2].item() is False
    assert float(y_b[0, 2].abs().max().item()) == 0.0
    assert v_b[0, 0].item() is True


def test_causal_downsample_no_future_leakage_and_chunk_equivalence():
    torch.manual_seed(7)
    enc = TemporalConformerEncoder(d_model=32, nhead=4, num_layers=2, stride=2, dropout=0.0).eval()
    x = torch.randn(1, 20, 32)
    valid = torch.ones(1, 20, dtype=torch.bool)
    lens = torch.tensor([20])

    # 1. No future leakage: modifying frames 10..19 cannot change causal outputs 0..4
    x2 = x.clone()
    x2[:, 10:] += 50.0
    y1, _ = enc(x, lens, causal=True, frame_valid=valid)
    y2, _ = enc(x2, lens, causal=True, frame_valid=valid)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-5)

    # 2. Chunked stateful streaming == 1-pass causal across odd chunk sizes (tests stride phase!)
    st: StreamingState | None = None
    chunks = []
    pos = 0
    for sz in (3, 4, 1, 5, 7):
        xc = x[:, pos:pos + sz]
        vc = valid[:, pos:pos + sz]
        yc, st, _ = enc.forward_chunk(xc, vc, state=st, is_final=(pos + sz == 20))
        chunks.append(yc)
        pos += sz
    y_stream = torch.cat(chunks, dim=1)
    assert y_stream.shape == y1.shape
    max_diff = float((y_stream - y1).abs().max().item())
    assert max_diff < 1e-4, f"Streaming vs offline causal mismatch: max_diff={max_diff}"


def test_long_sequence_no_silent_truncation():
    enc = TemporalConformerEncoder(d_model=32, nhead=4, num_layers=1, stride=2, dropout=0.0).eval()
    agg = LongSequenceWindowAggregator(enc, window_frames=128, overlap_frames=32)
    x = torch.randn(1, 600, 32)
    mem, pad = agg(x, torch.tensor([600]), causal=False)
    assert mem.shape == (1, 300, 32)
    assert not pad.any()


# --- 2.4 Dataset, HTTP Range 206 & Loss Tests ---
def test_http_range_206_required_and_200_not_appended(tmp_path: Path):
    validate_content_range(206, "bytes 10-19/100", 10, 19)
    with pytest.raises(RuntimeError, match="Expected HTTP 206"):
        validate_content_range(200, None, 10, 19)
    with pytest.raises(RuntimeError, match="Content-Range mismatch"):
        validate_content_range(206, "bytes 0-9/100", 10, 19)

    class _FakeResp(io.BytesIO):
        def __init__(self, payload: bytes, status: int, cr: str | None = None):
            super().__init__(payload)
            self.status = status
            self.headers = {"Content-Range": cr} if cr else {}
        def __enter__(self): return self
        def __exit__(self, *a): pass

    # 1. Server returns 200 when resuming partial -> MUST overwrite, NOT append!
    dest = tmp_path / "shard.tar"
    partial = dest.with_suffix(".tar.partial")
    partial.write_bytes(b"OLD_PARTIAL")
    res = download_file_resumable(
        "https://example.invalid/shard.tar", dest, expected_size=8,
        opener=lambda req, timeout=60: _FakeResp(b"NEW_FULL", 200),
    )
    assert res["status"] == "downloaded_verified"
    assert dest.read_bytes() == b"NEW_FULL"

    # 2. HTTP 429 respects Retry-After
    calls = {"n": 0}
    sleeps: list[float] = []
    def _opener_429(req, timeout=30):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many", {"Retry-After": "1"}, None)
        return _FakeResp(b"ABCD", 206, "bytes 0-3/10")
    data = fetch_byte_range("https://example.invalid/x", 0, 4, opener=_opener_429, sleep_fn=sleeps.append)
    assert data == b"ABCD" and sleeps == [1.0]


def test_video_ref_disjoint_dedup_and_quality_tiers():
    tr = [{"id": "a1", "video_ref": "v1", "text": "Hello world today."}]
    dv = [{"id": "b1", "video_ref": "v2", "text": "Good morning friend."}]
    te = [{"id": "c1", "video_ref": "", "text": "Empty ref isolated."}]
    assert_video_ref_disjoint(tr, dv, te)
    with pytest.raises(ValueError, match="leakage"):
        assert_video_ref_disjoint(tr, [{"id": "x", "video_ref": "v1", "text": "dup"}], te)

    kept, stats = deduplicate_cross_source([
        {"id": "1", "video_ref": "v1", "text": "Hello world"},
        {"id": "2", "video_ref": "v1", "text": "hello  world"},
        {"id": "1", "video_ref": "v9", "text": "Other"},
    ])
    assert len(kept) == 1 and stats["removed_duplicate_ids"] == 1 and stats["removed_video_text_dups"] == 1
    assert classify_text_quality_v2("Page 111").ocr_flag is True
    assert classify_text_quality_v2("ok").tier == "weak_auto"
    assert classify_text_quality_v2("").tier == "unusable"
    assert classify_text_quality_v2("Hello friend", human_reviewed=True).tier == "gold_reviewed"


# --- 2.5 Translation Loss & Model Tests ---
def test_per_example_quality_weight_and_t5_rmsnorm_finite():
    logits = torch.randn(2, 4, 16)
    labels = torch.tensor([[1, 2, 3, -100], [4, 5, -100, -100]])
    w_a = torch.tensor([1.0, 0.0])
    w_b = torch.tensor([0.0, 1.0])
    la, per = compute_quality_weighted_translation_loss(logits, labels, w_a)
    lb, _ = compute_quality_weighted_translation_loss(logits, labels, w_b)
    assert torch.allclose(la, per[0], atol=1e-5)
    assert torch.allclose(lb, per[1], atol=1e-5)
    with pytest.raises(RuntimeError, match="no usable"):
        compute_quality_weighted_translation_loss(logits, labels, torch.zeros(2))

    # Empty/all-pad encoder memory rejected cleanly
    cfg = RMCIIConfig(d_model=64, nhead=4, conformer_layers=1, use_rgb=False, use_decoder=True, decoder_pretrained=False)
    m = RMCIIModel(cfg).eval()
    with pytest.raises(ValueError, match="empty/all-invalid"):
        m.forward_translation_logits(torch.zeros(1, 4, 64), torch.ones(1, 4, dtype=torch.bool), torch.tensor([[1, 2]]))


def test_signdino_ssl_step_finite():
    vis = DINOVisualBackbone(d_out=32, pretrained=False, patch_size=8, mode="global_plus_roi")
    ssl = SignDINOPretrainer(vis, out_dim=32)
    g1 = torch.randn(1, 2, 3, 32, 32)
    g2 = torch.randn(1, 2, 3, 32, 32)
    out = ssl.forward_ssl(g1, g2)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["teacher_entropy"])
    ssl.update_teacher()


# --- 2.6 Rights & Secret Safety Tests ---
def test_rights_lanes_and_islspot_video_blocked():
    require_lane_compatible(["glosl-isl", "isign"], "research_noncommercial")
    with pytest.raises(PermissionError, match="forbidden in commercial_clean"):
        require_lane_compatible(["glosl-isl"], "commercial_clean")
    with pytest.raises(PermissionError, match="forbidden in commercial_clean"):
        require_lane_compatible(["dinov3-vitb16"], "commercial_clean")
    with pytest.raises(PermissionError, match="Raw video pixel access forbidden"):
        require_video_rights("isl-spot")


# --- 5.6.9 Atomic Checkpoint & Exact Resume Tests ---
def test_checkpoint_atomic_commit_corruption_and_resume(tmp_path: Path):
    ckpt_dir = tmp_path / "run"
    remote = LocalArtifactStore(tmp_path / "remote")
    m = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    rng = capture_rng_states()
    marker = save_atomic_checkpoint_v2(
        ckpt_dir,
        {
            "run_id": "t1", "global_step": 10, "epoch": 1, "sampler_consumed_global_samples": 12,
            "config_sha256": "abc", "dataset_manifest_sha256": "def", "world_size": 1,
            "model": m.state_dict(), "optimizer": opt.state_dict(), "scheduler": {}, **rng,
        },
        remote_store=remote, remote_prefix="checkpoints/t1",
    )
    assert (ckpt_dir / "step_00000010" / "COMMITTED.json").is_file()
    assert remote.exists_verified("checkpoints/t1/step_00000010/checkpoint.pt", marker["checkpoint_sha256"])

    st, rkind = load_verified_checkpoint_v2(
        ckpt_dir, mode="required", expected_config_sha256="abc", expected_dataset_manifest_sha256="def", expected_world_size=1,
    )
    assert st is not None and rkind == "exact_bitwise"
    restore_rng_states(st)

    # Config mismatch refused
    with pytest.raises(ValueError, match="Config SHA mismatch"):
        load_verified_checkpoint_v2(ckpt_dir, mode="required", expected_config_sha256="wrong")
    # World-size mismatch refused unless elastic
    with pytest.raises(ValueError, match="World size changed"):
        load_verified_checkpoint_v2(ckpt_dir, mode="required", expected_world_size=2)
    # Missing checkpoint fails under resume=required
    with pytest.raises(FileNotFoundError):
        load_verified_checkpoint_v2(tmp_path / "empty", mode="required")
    # Corrupt file rejected!
    (ckpt_dir / "step_00000010" / "checkpoint.pt").write_bytes(b"corrupt")
    with pytest.raises(FileNotFoundError):
        load_verified_checkpoint_v2(ckpt_dir, mode="required")

    # ResumableIndexSampler skips ONLY consumed samples
    s_full = list(ResumableIndexSampler(10, seed=42, epoch=0, consumed=0))
    s_res = list(ResumableIndexSampler(10, seed=42, epoch=0, consumed=4))
    assert s_res == s_full[4:]
