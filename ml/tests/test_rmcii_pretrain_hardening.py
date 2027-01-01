from __future__ import annotations

import hashlib
import numpy as np
import pytest
import torch

from islml.rmcii.datasets import classify_text_quality_v2
from islml.rmcii.fusion_temporal import TemporalConformerEncoder
from islml.rmcii.hf_shards import download_file_resumable
from islml.rmcii.model import compute_quality_weighted_translation_loss
from islml.rmcii.pose_encoders import GraphGroupEncoder
from islml.rmcii.schemas import QUALITY_WEIGHTS, SCHEMA_GLOSL_543, extract_region_crops_with_bounds
from islml.rmcii.storage import (
    LocalArtifactStore,
    load_verified_checkpoint_v2,
    restore_latest_remote_checkpoint,
    save_atomic_checkpoint_v2,
    save_best_model_v1,
    restore_best_model_v1,
)
from islml.rmcii.visual_backbone import DINOVisualBackbone


def test_ocr_page_furniture_is_not_translation_supervision() -> None:
    for text in ("Page 111", "Page number 113", "Unit 7", "New words", "blank", "64",
                 "<p>hello</p>", "Page 111. A man enters the room."):
        quality = classify_text_quality_v2(text)
        assert quality.tier == "unusable"
        assert quality.ocr_flag is True
        assert QUALITY_WEIGHTS[quality.tier] == 0.0


def test_natural_caption_remains_unverified_silver_not_gold() -> None:
    quality = classify_text_quality_v2("One day, Akbar drew a line on the floor.")
    assert quality.tier == "weak_auto"
    assert QUALITY_WEIGHTS[quality.tier] == 0.20
    assert quality.human_reviewed is False
    assert quality.reason == "source_caption_alignment_unverified"


def test_region_cropper_rejects_batched_landmarks() -> None:
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    pose = np.zeros((1, 543, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="one frame"):
        extract_region_crops_with_bounds(frame, pose, SCHEMA_GLOSL_543)


def test_sparse_graph_encoder_is_finite_and_differentiable_across_chunks() -> None:
    encoder = GraphGroupEncoder(
        num_nodes=468,
        d_model=32,
        edges=tuple((i, i + 1) for i in range(467)),
        frame_chunk_size=8,
    )
    pts = torch.randn(2, 17, 468, 4, requires_grad=True)
    pts.data[..., 3].sigmoid_()
    ts = torch.arange(17, dtype=torch.float32).repeat(2, 1) / 25.0
    tokens, present = encoder(pts, timestamps=ts, fps=25.0)
    assert tokens.shape == (2, 17, 32)
    assert present.shape == (2, 17)
    assert torch.isfinite(tokens).all()
    tokens.sum().backward()
    assert pts.grad is not None and torch.isfinite(pts.grad).all()


def test_causal_offline_equals_stateful_streaming_beyond_cache_window() -> None:
    torch.manual_seed(4)
    encoder = TemporalConformerEncoder(
        d_model=32, nhead=4, num_layers=2, stride=2, dropout=0.0, max_cache_len=7
    ).eval()
    x = torch.randn(1, 93, 32)
    valid = torch.ones(1, 93, dtype=torch.bool)
    lengths = torch.tensor([93])
    with torch.no_grad():
        offline, offline_pad = encoder(x, lengths, causal=True, frame_valid=valid)
        state = None
        streamed, stream_valid = [], []
        for start in range(0, 93, 13):
            part, state, part_valid = encoder.forward_chunk(
                x[:, start:start + 13],
                valid[:, start:start + 13],
                state,
                is_final=(start + 13 >= 93),
            )
            streamed.append(part)
            stream_valid.append(part_valid)
        streamed = torch.cat(streamed, dim=1)
        stream_valid = torch.cat(stream_valid, dim=1)
    assert offline.shape == streamed.shape
    assert torch.allclose(offline, streamed, atol=2e-5, rtol=2e-5)
    assert torch.equal(~offline_pad, stream_valid)


def test_unmapped_regions_are_not_marked_as_grounded() -> None:
    backbone = DINOVisualBackbone(
        model_name="facebook/dinov2-base",
        d_out=32,
        chunk_size=2,
        pretrained=False,
        patch_size=16,
        mode="global_plus_roi",
    ).eval()
    frames = torch.rand(1, 2, 3, 64, 64)
    with torch.no_grad():
        _, present, _, _ = backbone(frames, norm_bounds=None, rgb_mask=torch.ones(1, 2, dtype=torch.bool))
    assert present.shape == (1, 2, 5)
    assert present[..., 0].all()
    assert not present[..., 1:].any()


def test_quality_weighted_loss_excludes_zero_weight_example() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 11, requires_grad=True)
    labels = torch.tensor([[1, 2, 3], [4, 5, -100]])
    full_loss, _ = compute_quality_weighted_translation_loss(
        logits.detach(), labels, torch.tensor([1.0, 0.0]), validate_values=True
    )
    weak_loss, per_example = compute_quality_weighted_translation_loss(
        logits, labels, torch.tensor([0.20, 0.0]), validate_values=True
    )
    assert torch.allclose(weak_loss, full_loss * 0.20, atol=1e-6, rtol=1e-6)
    weak_loss.backward()
    assert torch.isfinite(weak_loss)
    assert logits.grad is not None
    assert torch.equal(logits.grad[1], torch.zeros_like(logits.grad[1]))
    assert torch.isfinite(per_example).all()


def test_remote_checkpoint_round_trip_restores_latest_verified_step(tmp_path) -> None:
    source = tmp_path / "local-source"
    remote = LocalArtifactStore(tmp_path / "remote")
    source.mkdir()
    payload = {
        "run_id": "test",
        "global_step": 3,
        "epoch": 1,
        "sampler_consumed_global_samples": 17,
        "config_sha256": "cfg",
        "dataset_manifest_sha256": "data",
        "world_size": 1,
        "backend": "cpu_dev",
        "tiny_tensor": torch.tensor([1.0, 2.0]),
    }
    save_atomic_checkpoint_v2(
        source,
        payload,
        remote_store=remote,
        remote_prefix="checkpoints/test",
    )
    restored_dir = tmp_path / "fresh-session" / "checkpoints"
    assert restore_latest_remote_checkpoint(remote, "checkpoints/test", restored_dir) == 3
    restored, kind = load_verified_checkpoint_v2(
        restored_dir,
        mode="required",
        expected_config_sha256="cfg",
        expected_dataset_manifest_sha256="data",
        expected_world_size=1,
    )
    assert kind == "exact_bitwise"
    assert restored is not None
    assert restored["sampler_consumed_global_samples"] == 17
    assert torch.equal(restored["tiny_tensor"], torch.tensor([1.0, 2.0]))


def test_artifact_store_blocks_parent_path_traversal(tmp_path) -> None:
    store = LocalArtifactStore(tmp_path / "store")
    with pytest.raises(ValueError, match="traversal"):
        store._dest("../escape/checkpoint.pt")


def test_artifact_store_list_versions_with_relative_root(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    monkeypatch.chdir(tmp_path)
    store = LocalArtifactStore(Path("rel_store"))
    src = tmp_path / "blob.bin"
    src.write_bytes(b"hello")
    import hashlib
    store.put_atomic("checkpoints/r1/blob.bin", str(src), hashlib.sha256(b"hello").hexdigest())
    versions = store.list_versions("checkpoints/r1")
    assert len(versions) == 1
    assert versions[0].key == "checkpoints/r1/blob.bin"
    store.delete_prefix("checkpoints/r1")
    assert store.list_versions("checkpoints/r1") == []


class _FakeResponse:
    def __init__(self, body: bytes, status: int, headers: dict[str, str]):
        self._body = body
        self._status = status
        self._headers = headers
        self._offset = 0

    @property
    def status(self) -> int:
        return self._status

    @property
    def headers(self) -> dict[str, str]:
        return self._headers

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self._body) - self._offset
        part = self._body[self._offset:self._offset + size]
        self._offset += len(part)
        return part


def test_resumable_download_appends_only_exact_http_206_range(tmp_path) -> None:
    payload = b"abcdef"
    dest = tmp_path / "shard.bin"
    partial = dest.with_suffix(".bin.partial")
    partial.write_bytes(b"ab")
    response = _FakeResponse(
        b"cdef",
        206,
        {"Content-Range": "bytes 2-5/6"},
    )
    result = download_file_resumable(
        "https://example.invalid/shard",
        dest,
        expected_size=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        opener=lambda *_args, **_kwargs: response,
    )
    assert result["status"] == "downloaded_verified"
    assert dest.read_bytes() == payload
    assert not partial.exists()


def test_resumable_download_rejects_wrong_content_range_without_appending(tmp_path) -> None:
    dest = tmp_path / "shard.bin"
    partial = dest.with_suffix(".bin.partial")
    partial.write_bytes(b"ab")
    response = _FakeResponse(
        b"cdef",
        206,
        {"Content-Range": "bytes 0-3/6"},
    )
    with pytest.raises(RuntimeError, match="offset mismatch"):
        download_file_resumable(
            "https://example.invalid/shard",
            dest,
            expected_size=6,
            opener=lambda *_args, **_kwargs: response,
        )
    assert partial.read_bytes() == b"ab"
    assert not dest.exists()


def test_resumable_download_restarts_when_server_ignores_range_with_200(tmp_path) -> None:
    payload = b"abcdef"
    dest = tmp_path / "shard.bin"
    partial = dest.with_suffix(".bin.partial")
    partial.write_bytes(b"old-partial-data")
    response = _FakeResponse(payload, 200, {})
    download_file_resumable(
        "https://example.invalid/shard",
        dest,
        expected_size=len(payload),
        expected_sha256=hashlib.sha256(payload).hexdigest(),
        opener=lambda *_args, **_kwargs: response,
    )
    assert dest.read_bytes() == payload
    assert not partial.exists()


def test_best_model_checkpoint_is_separately_committed_and_restorable(tmp_path) -> None:
    remote = LocalArtifactStore(tmp_path / "remote-best")
    run_dir = tmp_path / "best-run"
    expected = {"layer.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    marker = save_best_model_v1(
        run_dir, expected, epoch=4, validation_loss=0.123,
        remote_store=remote, remote_prefix="checkpoints/best-test",
    )
    assert marker["epoch"] == 4
    restored = restore_best_model_v1(
        tmp_path / "fresh-session",
        remote_store=remote, remote_prefix="checkpoints/best-test",
    )
    assert restored is not None
    assert restored["epoch"] == 4
    assert restored["validation_loss"] == pytest.approx(0.123)
    assert torch.equal(restored["model"]["layer.weight"], expected["layer.weight"])


def test_rank_shard_sampler_partitions_without_overlap_or_drop() -> None:
    from islml.rmcii.datasets import ResumableIndexSampler
    from islml.rmcii.train_full import RankShardSampler

    base0 = ResumableIndexSampler(37, seed=42, epoch=1, consumed=5)
    base1 = ResumableIndexSampler(37, seed=42, epoch=1, consumed=5)
    r0 = list(RankShardSampler(base0, rank=0, world_size=2))
    r1 = list(RankShardSampler(base1, rank=1, world_size=2))
    expected = list(ResumableIndexSampler(37, seed=42, epoch=1, consumed=5))
    assert len(set(r0).intersection(r1)) == 0
    assert set(r0).union(r1) == set(expected)
    assert len(r0) + len(r1) == len(expected)


def test_ddp_fails_closed_without_torchrun(monkeypatch: pytest.MonkeyPatch) -> None:
    from islml.rmcii.train_full import detect_backend

    monkeypatch.setenv("WORLD_SIZE", "1")
    with pytest.raises(RuntimeError, match="torchrun"):
        detect_backend("cuda_ddp")


def test_include_isolated_dataset_reads_real_cache_schema() -> None:
    from pathlib import Path
    from islml.rmcii.datasets import IncludeIsolatedDataset

    mf = Path("data/include/manifest.jsonl")
    cache = Path("data/cache")
    if not mf.is_file() or not cache.is_dir():
        pytest.skip("Local INCLUDE cache not present")
    ds = IncludeIsolatedDataset(mf, cache, split="train")
    assert len(ds) == 2651
    assert len(ds.labels) == 262
    item = ds[0]
    assert item["pose"].shape[1:] == (81, 4)
    assert item["timestamps"].shape == (item["length"],)
