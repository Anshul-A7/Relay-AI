"""Tests for the fast DINOv2 feature-cache extractor, cached trainer & clean 4-cell notebook."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from islml.rmcii.extract_dinov2_features import extract_features_to_chunks
from islml.rmcii.train_cached_isign import CachedFeatureDataset, CachedSignTranslator


def _write_tiny_mp4(path: Path, frames: int = 8) -> None:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64))
    for i in range(frames):
        img = np.full((64, 64, 3), i * 25, dtype=np.uint8)
        w.write(img)
    w.release()


def test_extract_features_chunks_and_resume_skip(tmp_path: Path) -> None:
    v1 = tmp_path / "v1.mp4"
    v2 = tmp_path / "v2.mp4"
    _write_tiny_mp4(v1, 6)
    _write_tiny_mp4(v2, 8)
    mf = tmp_path / "mf.jsonl"
    mf.write_text("\n".join([
        json.dumps({"id": "c1", "split": "train", "text": "Hello how are you", "video_path": str(v1)}),
        json.dumps({"id": "c2", "split": "val", "text": "I am fine thank you", "video_path": str(v2)}),
    ]) + "\n", encoding="utf-8")
    out_dir = tmp_path / "feats"
    s1 = extract_features_to_chunks(
        mf, out_dir, max_frames=4, image_size=56, batch_videos=2, chunk_size=2,
        pretrained=False, device_str="cpu",
    )
    assert s1["saved_clips"] == 2
    assert s1["skipped_already_cached"] == 0
    # Re-run MUST skip already-verified chunk!
    s2 = extract_features_to_chunks(
        mf, out_dir, max_frames=4, image_size=56, batch_videos=2, chunk_size=2,
        pretrained=False, device_str="cpu",
    )
    assert s2["skipped_already_cached"] == 2

    tr = CachedFeatureDataset(out_dir, split="train")
    va = CachedFeatureDataset(out_dir, split="val")
    assert len(tr) == 1 and len(va) == 1
    assert tr[0]["feat"].shape == (4, 64)
    assert tr[0]["feat"].dtype == np.float16


def test_cached_sign_translator_forward_backward_contrastive() -> None:
    m = CachedSignTranslator(d_feat=64, d_model=32, conformer_layers=1, decoder_pretrained=False)
    feats = torch.randn(3, 6, 64)
    lens = torch.tensor([6, 5, 4])
    labels = torch.tensor([[1, 2, 3, 1], [4, 5, 1, -100], [6, 7, 8, 1]])
    out = m(feats, lens, labels, contrastive=True)
    assert out["logits"].shape[:2] == labels.shape
    loss = out["contrastive_loss"] + torch.nn.functional.cross_entropy(
        out["logits"].transpose(1, 2), labels, ignore_index=-100
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert m.in_proj[0].weight.grad is not None
    assert m.contrast_sign_proj[0].weight.grad is not None
    assert m.t5.lm_head.weight.grad is not None
    cos = m.encoder_cos(out["memory"], out["enc_pad"])
    assert -1.0 <= cos <= 1.0


def test_clean_4cell_fast_notebook_compiles() -> None:
    nb = json.loads(Path("notebooks/rmcii_fast_isign_train.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for i, c in enumerate(code_cells, 1):
        ast.parse("".join(c["source"]), filename=f"fast_cell_{i}.py")
