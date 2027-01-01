"""End-to-end acceptance tests for Relay RMCII multimodal RGB + Pose + Contrastive + Backend stack."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from islml.rmcii.isign_multimodal import (
    build_isign_audit_manifest,
    classify_isign_caption,
    collate_multimodal,
)
from islml.rmcii.model import RMCIIConfig, RMCIIModel, compute_quality_weighted_translation_loss
from islml.rmcii.schemas import SCHEMA_GLOSL_543
from islml.rmcii.train_multimodal import export_candidate_bundle


def test_isign_caption_policy_and_dedup_manifest(tmp_path: Path) -> None:
    assert classify_isign_caption("Page 111")[0] == 0.0
    assert classify_isign_caption("hello")[0] == 0.35
    assert classify_isign_caption("The student walked into the university library.")[0] == 0.85

    isign_csv = tmp_path / "iSign_v1.1.csv"
    with isign_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["uid", "video_id", "text"])
        w.writeheader()
        w.writerow({"uid": "v1_0", "video_id": "v1", "text": "Hello, how are you doing today?"})
        w.writerow({"uid": "v1_1", "video_id": "v1", "text": "I am going to the hospital now."})
        w.writerow({"uid": "v2_0", "video_id": "v2", "text": "Page 114"})
        w.writerow({"uid": "v3_0", "video_id": "v3", "text": "Please help me find the train station."})

    wp_csv = tmp_path / "word-presence-dataset_v1.1.csv"
    with wp_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["uid", "word", "present"])
        w.writeheader()
        w.writerow({"uid": "v1_0", "word": "hello", "present": "1"})
        w.writerow({"uid": "v1_1", "word": "hospital", "present": "1"})

    glosl_csv = tmp_path / "glosl.csv"
    with glosl_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "text"])
        w.writeheader()
        w.writerow({"id": "g1", "text": "Hello how are you doing today"})

    out_mf = tmp_path / "isign_manifest.jsonl"
    rep = build_isign_audit_manifest(
        isign_csv, out_mf, word_presence_csv=wp_csv, glosl_annotations_csv=glosl_csv, min_word_freq=1
    )
    assert rep["kept_rows"] == 3
    assert rep["stats"]["dropped_unusable_text"] == 1
    assert rep["stats"]["overlaps_glosl_text"] == 1
    assert rep["word_vocab_size"] == 2
    rows = [json.loads(ln) for ln in out_mf.read_text("utf-8").splitlines() if ln.strip()]
    v1_splits = {r["split"] for r in rows if r["video_id"] == "v1"}
    assert len(v1_splits) == 1  # video-ID disjoint!


def test_multimodal_joint_rgb_pose_contrastive_presence_gradients() -> None:
    torch.manual_seed(0)
    cfg = RMCIIConfig(
        d_model=32, nhead=4, conformer_layers=2, dropout=0.0,
        use_rgb=True, vision_pretrained=False,
        use_decoder=True, decoder_pretrained=False,
        num_word_vocab=5,
    )
    m = RMCIIModel(cfg)
    rgb = torch.rand(2, 6, 3, 64, 64)
    rgb_m = torch.ones(2, 6, dtype=torch.bool)
    nb = torch.tensor([[[0.0, 0.0, 0.5, 0.5]] * 4] * 6).unsqueeze(0).repeat(2, 1, 1, 1)
    rcm = torch.ones(2, 6, 4, dtype=torch.bool)
    pose = torch.randn(2, 6, 543, 4)
    pose[..., 3] = 0.9
    ts = torch.arange(6, dtype=torch.float32).repeat(2, 1) / 25.0
    lens = torch.tensor([6, 5])
    labels = torch.tensor([[1, 2, 3, 1], [4, 5, 6, -100]])
    qw = torch.tensor([0.85, 0.85])
    wp_tgt = torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 1.0]])

    out = m(
        lengths=lens, pose=pose, pose_schema=SCHEMA_GLOSL_543, timestamps=ts, labels=labels,
        rgb_frames=rgb, rgb_mask=rgb_m, norm_bounds=nb, region_crop_mask=rcm,
        compute_heads=True, compute_contrastive=True,
    )
    t_loss, _ = compute_quality_weighted_translation_loss(out["translation_logits"], labels, qw)
    c_loss = out["contrastive_loss"]
    g_loss = out["grounding_loss"]
    p_loss = torch.nn.functional.binary_cross_entropy_with_logits(out["heads"]["sign_presence_logits"], wp_tgt)
    total = t_loss + 0.25 * c_loss + 0.30 * p_loss + 0.10 * g_loss
    assert torch.isfinite(total)
    total.backward()

    # Prove gradients flow simultaneously into RGB visual, pose, fusion, contrastive, presence & T5!
    assert m.visual is not None and m.visual.frame_proj[0].weight.grad is not None
    assert m.pose543_enc.body_enc.in_proj[0].weight.grad is not None
    assert m.contrast_sign_proj[0].weight.grad is not None
    assert m.sign_presence_head is not None and m.sign_presence_head.weight.grad is not None
    assert m.t5.lm_head.weight.grad is not None


def test_encoder_collapse_detector_distinguishes_collapsed_vs_diverse() -> None:
    cfg = RMCIIConfig(d_model=16, nhead=4, conformer_layers=1, use_rgb=False, use_decoder=False)
    m = RMCIIModel(cfg).eval()
    pad = torch.zeros(4, 3, dtype=torch.bool)
    collapsed = torch.ones(4, 3, 16)
    assert m.encoder_cosine_sim_offdiag(collapsed, pad) > 0.99
    diverse = torch.randn(4, 3, 16)
    assert m.encoder_cosine_sim_offdiag(diverse, pad) < 0.7


def test_predict_sequence_abstains_on_empty_input() -> None:
    cfg = RMCIIConfig(d_model=16, nhead=4, conformer_layers=1, use_rgb=False, use_decoder=False)
    m = RMCIIModel(cfg).eval()
    res = m.predict_sequence(
        lengths=torch.tensor([4]),
        tokenizer=None,
        pose=torch.zeros(1, 4, 543, 4),
        pose_schema=SCHEMA_GLOSL_543,
    )
    assert res["abstained"] is True
    assert res["text"] == ""
    assert res["activeSigning"] is False


def test_export_candidate_bundle_writes_complete_package(tmp_path: Path) -> None:
    cfg = RMCIIConfig(d_model=16, nhead=4, conformer_layers=1, use_rgb=False, use_decoder=False, num_word_vocab=2)
    m = RMCIIModel(cfg)
    exp_dir = tmp_path / "export"
    manifest = export_candidate_bundle(
        tmp_path, cfg, ["hello", "thanks"],
        {"head_status": m.head_status(), "metrics_dev": {"bleu": 1.2}},
        {"epoch": 3, "model": m.state_dict()},
        exp_dir,
    )
    assert manifest["kind"] == "rmcii_multimodal"
    for fname in ("manifest.json", "config.json", "model.pt", "word_vocab.json", "eval_summary.json"):
        assert (exp_dir / fname).is_file()


def test_backend_exposes_rmcii_multimodal_slot_and_503_when_missing(tmp_path: Path) -> None:
    from islserver.app import create_app
    from islserver.config import Settings

    s = Settings(
        model_dir=tmp_path / "models/current",
        data_root=tmp_path / "data",
        perception_model=tmp_path / "none.task",
        phrases=tmp_path / "phrases.json",
    )
    app = create_app(settings=s)
    client = TestClient(app)
    r = client.get("/api/models")
    assert r.status_code == 200
    ids = [m["id"] for m in r.json()["models"]]
    assert "rmcii_multimodal" in ids
    r2 = client.post("/api/translate/video", content=b"fake")
    assert r2.status_code == 503


def test_clean_3cell_multimodal_notebook_compiles() -> None:
    nb_p = Path("notebooks/rmcii_multimodal_train.ipynb")
    nb = json.loads(nb_p.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 3
    for i, c in enumerate(code_cells, 1):
        src = "".join(c["source"])
        ast.parse(src, filename=f"cell_{i}.py")
