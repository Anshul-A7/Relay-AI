"""Verify real DINOv2 + canonical 553-pt Holistic + 4-region RGB crops on a retained INCLUDE MOV.

Proves the RGB + 553-pt multimodal pathway of RMCII executes end-to-end on real video pixels
with real pretrained facebook/dinov2-base (Apache-2.0) and real MediaPipe Holistic landmarks,
WITHOUT modifying data/cache/ or models/current/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/src"))

from islml.rmcii import RMCIIConfig, RMCIIModel, SCHEMA_HOLISTIC_553
from islml.rmcii.schemas import extract_region_crops_553


def extract_553_frame(rgb: np.ndarray, landmarker, t_ms: int) -> np.ndarray:
    """Extract canonical mediapipe-holistic-553x4-v1 (33 pose + 478 face + 21 LH + 21 RH)."""
    import mediapipe as mp
    res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)
    out = np.zeros((553, 4), dtype=np.float32)

    def _fill(pts_list, offset: int, count: int, use_vis: bool) -> None:
        if not pts_list:
            return
        for i, pt in enumerate(pts_list[:count]):
            v = float(getattr(pt, "visibility", 1.0)) if use_vis else 1.0
            out[offset + i] = [float(pt.x), float(pt.y), float(pt.z), v]

    _fill(getattr(res, "pose_landmarks", None), 0, 33, True)
    _fill(getattr(res, "face_landmarks", None), 33, 478, False)
    _fill(getattr(res, "left_hand_landmarks", None), 511, 21, False)
    _fill(getattr(res, "right_hand_landmarks", None), 532, 21, False)
    return out


def main() -> None:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    sample_mov = ROOT / "data/include/videos/hello/MVI_0029.MOV"
    task_path = ROOT / "models/perception/holistic_landmarker.task"
    opts = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(task_path)),
        running_mode=vision.RunningMode.VIDEO,
    )
    cap = cv2.VideoCapture(str(sample_mov))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    rgb_list: list[np.ndarray] = []
    pose_list: list[np.ndarray] = []
    crop_masks: list[np.ndarray] = []
    t0 = time.monotonic()
    with vision.HolisticLandmarker.create_from_options(opts) as lm:
        idx = 0
        while len(rgb_list) < 8:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % 5 == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                p553 = extract_553_frame(rgb, lm, int(idx * 1000.0 / fps))
                _, rmask = extract_region_crops_553(rgb, p553, crop_size=224)
                small = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
                rgb_list.append(small)
                pose_list.append(p553)
                crop_masks.append(rmask)
            idx += 1
    cap.release()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgb_t = torch.from_numpy(np.stack(rgb_list)).permute(0, 3, 1, 2).float().div(255.0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    rgb_t = ((rgb_t - mean) / std).unsqueeze(0).to(dev)
    pose_t = torch.from_numpy(np.stack(pose_list)).unsqueeze(0).to(dev)
    lens = torch.tensor([len(rgb_list)], device=dev)

    cfg = RMCIIConfig(
        name="rmcii_dinov2_base_553_verify",
        d_model=256, nhead=4, conformer_layers=2,
        use_rgb=True, vision_model="facebook/dinov2-base", vision_pretrained=True,
        vision_chunk_size=2, freeze_vision=True,
        use_decoder=False,
    )
    model = RMCIIModel(cfg).to(dev).eval()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        enc = model.encode_sequence(lengths=lens, pose=pose_t, pose_schema=SCHEMA_HOLISTIC_553, rgb_frames=rgb_t)
        heads = model.forward_heads(enc["memory"], enc["enc_pad"])
    vram_mb = (torch.cuda.max_memory_allocated() / 1048576) if dev.type == "cuda" else 0.0

    report = {
        "verified": True,
        "sample_video": sample_mov.relative_to(ROOT).as_posix(),
        "schema": SCHEMA_HOLISTIC_553,
        "vision_model": "facebook/dinov2-base",
        "frames_tested": len(rgb_list),
        "region_mask_means": [round(float(np.stack(crop_masks)[:, i].mean()), 3) for i in range(4)],
        "memory_shape": list(enc["memory"].shape),
        "region_attn_shape": list(enc["region_attn"].shape),
        "grounding_loss": round(float(enc["grounding_loss"]), 5),
        "gate_diag": enc["gate_diag"],
        "isolated_logits_shape": list(heads["isolated_logits"].shape),
        "peak_vram_mb": round(vram_mb, 1),
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    out_p = ROOT / "audit/data_quality/rmcii_dinov2_553_verify.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
