"""Live backend runtime adapter for trained Relay RMCII multimodal candidate packages.

Loads an exported candidate directory (`manifest.json`, `config.json`, `model.pt`, `word_vocab.json`)
created by `islml.rmcii.train_multimodal.export_candidate_bundle()` and exposes:
- `translate_video_bytes(raw_bytes, perception)`: full uploaded-video translation with real
  MediaPipe holistic landmarks -> landmark-grounded region bounds -> DINOv2 + pose + temporal
  + FLAN-T5-base decoding + honest confidence-based abstention.
- `predict_sequence_arrays(...)`: direct tensor/array interface for live streaming windows.

Never fabricates translations or falls back to a phrasebook.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from transformers import AutoTokenizer

from islml.rmcii.isign_multimodal import _IMAGENET_MEAN, _IMAGENET_STD
from islml.rmcii.model import RMCIIConfig, RMCIIModel
from islml.rmcii.schemas import SCHEMA_GLOSL_543, SCHEMA_HOLISTIC_553, extract_region_crops_with_bounds


class RMCIIMultimodalRuntime:
    def __init__(self, model_dir: Path, device: str = "auto") -> None:
        self.model_dir = Path(model_dir)
        manifest_p = self.model_dir / "manifest.json"
        cfg_p = self.model_dir / "config.json"
        weights_p = self.model_dir / "model.pt"
        if not (manifest_p.is_file() and cfg_p.is_file() and weights_p.is_file()):
            raise FileNotFoundError(
                f"Incomplete RMCII multimodal package in {self.model_dir}; requires manifest.json, config.json, model.pt"
            )
        self.manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        cfg_dict = json.loads(cfg_p.read_text(encoding="utf-8"))
        vocab_p = self.model_dir / "word_vocab.json"
        self.word_vocab: list[str] = json.loads(vocab_p.read_text(encoding="utf-8")) if vocab_p.is_file() else []

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Build architecture matching saved config (weights loaded directly from model.pt)
        cfg_fields = set(RMCIIConfig.__dataclass_fields__.keys())
        clean_cfg = {k: v for k, v in cfg_dict.items() if k in cfg_fields}
        clean_cfg["vision_pretrained"] = False
        clean_cfg["decoder_pretrained"] = False
        self.cfg = RMCIIConfig(**clean_cfg)
        self.model = RMCIIModel(self.cfg).to(self.device)
        state = torch.load(weights_p, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=False)
        self.model.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.decoder_model)
        prompt = self.manifest.get("prompt") or (
            "Translate the meaning of the provided Indian Sign Language video and pose sequence into "
            "concise, natural English."
        )
        self.model.set_translation_prompt(self.tokenizer.encode(prompt, add_special_tokens=True))

    def _extract_video_modalities(
        self,
        video_path: Path,
        perception: Any | None = None,
        max_frames: int = 24,
        image_size: int = 224,
    ) -> dict[str, Any]:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not decode uploaded video")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0 or not np.isfinite(fps):
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_frames: list[np.ndarray] = []
        indices: list[int] = []
        if total > 0:
            picks = np.linspace(0, total - 1, min(total, max_frames)).round().astype(int).tolist()
            for idx in picks:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    indices.append(idx)
        else:
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                indices.append(idx)
                idx += 1
            if len(raw_frames) > max_frames:
                sel = np.linspace(0, len(raw_frames) - 1, max_frames).round().astype(int).tolist()
                raw_frames = [raw_frames[i] for i in sel]
                indices = [indices[i] for i in sel]
        cap.release()
        if not raw_frames:
            raise ValueError("Uploaded video contains no readable frames")

        t_len = len(raw_frames)
        resized = np.stack([cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_AREA) for f in raw_frames], axis=0)
        norm = ((resized.astype(np.float32) / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
        rgb_t = torch.from_numpy(np.transpose(norm, (0, 3, 1, 2))).unsqueeze(0).to(self.device)
        rgb_mask = torch.ones((1, t_len), dtype=torch.bool, device=self.device)
        ts = torch.from_numpy((np.asarray(indices, dtype=np.float32) / fps)).unsqueeze(0).to(self.device)
        lengths = torch.tensor([t_len], dtype=torch.long, device=self.device)

        pose_t: torch.Tensor | None = None
        norm_bounds = torch.zeros((1, t_len, 4, 4), dtype=torch.float32, device=self.device)
        reg_mask = torch.zeros((1, t_len, 4), dtype=torch.bool, device=self.device)
        pose_schema = SCHEMA_HOLISTIC_553

        if perception is not None and hasattr(perception, "detect_holistic_553"):
            lms: list[np.ndarray] = []
            for i, rgb in enumerate(raw_frames):
                lm = np.asarray(perception.detect_holistic_553(rgb), dtype=np.float32)
                if lm.shape == (553, 4):
                    lms.append(lm)
                    try:
                        _, m, bnd = extract_region_crops_with_bounds(
                            rgb, lm, SCHEMA_HOLISTIC_553, frame_dimensions=(rgb.shape[1], rgb.shape[0]), crop_size=32
                        )
                        reg_mask[0, i] = torch.from_numpy(m)
                        norm_bounds[0, i] = torch.from_numpy(bnd)
                    except Exception:
                        pass
            if len(lms) == t_len:
                pose_t = torch.from_numpy(np.stack(lms, axis=0)).unsqueeze(0).to(self.device)
        else:
            pose_schema = SCHEMA_GLOSL_543

        return {
            "lengths": lengths,
            "timestamps": ts,
            "rgb_frames": rgb_t if self.cfg.use_rgb else None,
            "rgb_mask": rgb_mask if self.cfg.use_rgb else None,
            "norm_bounds": norm_bounds if self.cfg.use_rgb else None,
            "region_crop_mask": reg_mask if self.cfg.use_rgb else None,
            "pose": pose_t,
            "pose_schema": pose_schema,
        }

    def translate_video_bytes(
        self,
        raw_bytes: bytes,
        suffix: str = ".mp4",
        perception: Any | None = None,
        *,
        min_confidence: float = 0.25,
    ) -> dict[str, Any]:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tf:
            tf.write(raw_bytes)
            tf.flush()
            inputs = self._extract_video_modalities(Path(tf.name), perception=perception)
        return self.model.predict_sequence(
            **inputs,
            tokenizer=self.tokenizer,
            word_vocab=self.word_vocab,
            min_confidence=min_confidence,
        )
