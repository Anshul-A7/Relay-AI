"""Load a packaged model (PyTorch or slim ONNX Runtime) and interpret one phrase.

Includes transparent input-quality rejection (no-detection / all-zero / low-visibility)
and top-1/top-2 margin + temperature scaling diagnostics without mutating frozen manifests.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .features import FEATURE_SCHEMA
from .features_v2 import FEATURE_SCHEMA_V2, derive_v2_keypoints

SUPPORTED_SCHEMAS = (FEATURE_SCHEMA, FEATURE_SCHEMA_V2)


@dataclass(frozen=True)
class Interpretation:
    text: str
    signs: list[str]
    confidence: float
    accepted: bool
    kind: str  # "translation" | "phrasebook" | "signs" | "none"
    latency_ms: float = field(default=0.0)
    alternatives: list[str] = field(default_factory=list)
    margin: float = field(default=0.0)
    rejection_reason: str | None = field(default=None)
    open_set_calibrated: bool = field(default=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _check_input_quality(data: dict[str, np.ndarray], min_detect_frac: float = 0.15) -> str | None:
    """Reject empty, non-finite, or no-hand/no-person windows before running softmax classification."""
    kp = data.get("keypoints")
    mask = data.get("mask")
    if kp is None or mask is None or len(mask) < 4:
        return "too_short"
    if not np.isfinite(kp).all():
        return "non_finite_keypoints"
    if not np.any(kp[:, :, :3]):
        return "empty_keypoints"
    # mask columns: (body, left_hand, right_hand, face, pose)
    hand_present = (mask[:, 1].astype(bool) | mask[:, 2].astype(bool)) if mask.shape[1] >= 3 else np.zeros(len(mask), bool)
    pose_present = mask[:, 4].astype(bool) if mask.shape[1] >= 5 else np.zeros(len(mask), bool)
    if float(pose_present.mean()) < min_detect_frac:
        return "no_person_detected"
    if float(hand_present.mean()) < min_detect_frac:
        return "no_hands_detected"
    return None


class Interpreter:
    def __init__(self, folder: Path, device: str = "auto") -> None:
        self.manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        self.schema = str(self.manifest.get("featureSchema", ""))
        if self.schema not in SUPPORTED_SCHEMAS:
            raise ValueError(f"model uses features {self.schema!r}, server supports {SUPPORTED_SCHEMAS}")

        onnx_path = folder / "model.onnx"
        weights = folder / "model.safetensors"
        prefer_onnx = os.environ.get("ISL_RUNTIME", "").lower() == "onnx"
        try:
            import torch  # noqa: F401
            has_torch = True
        except ImportError:
            has_torch = False

        use_onnx = onnx_path.is_file() and (prefer_onnx or not has_torch or not weights.is_file())
        if use_onnx:
            import onnxruntime as ort

            expected = self.manifest.get("onnxSha256")
            if expected and _sha256(onnx_path) != expected:
                raise ValueError("ONNX model weights do not match the manifest hash")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS") or 1)
            opts.inter_op_num_threads = 1
            self._backend = "onnx"
            self._ort = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
            cfg_dict = self.manifest["config"]
            self.cfg: Any = SimpleNamespace(
                body_size=int(cfg_dict.get("body_size", 8)),
                part_size=int(cfg_dict.get("part_size", 8)),
            )
            self.device = "cpu (onnx)"
            self.model = None
            self.tokenizer = None
            return

        if not weights.is_file():
            raise FileNotFoundError(f"neither {onnx_path.name} nor {weights.name} exists in {folder}")
        if _sha256(weights) != self.manifest["sha256"]:
            raise ValueError("model weights do not match the manifest hash")

        import torch
        from safetensors.torch import load_file

        from .model import ModelConfig, SignModel
        from .text import TextTokenizer

        self._backend = "torch"
        cfg_dict = self.manifest.get("config")
        if cfg_dict is None:
            best_pt = folder / "best.pt"
            if not best_pt.is_file():
                raise KeyError(f"manifest in {folder} lacks 'config' and {best_pt.name} is missing")
            pt_meta = torch.load(best_pt, map_location="cpu", weights_only=True)
            cfg_dict = pt_meta["config"]
        self.cfg = ModelConfig.from_dict(cfg_dict)
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        base_model = SignModel(self.cfg)
        state = load_file(weights)
        if self.schema == FEATURE_SCHEMA_V2:
            v2_dim = int(state["proj.0.weight"].shape[1])

            class _V2Wrap(torch.nn.Module):
                def __init__(self, base: SignModel, in_dim: int) -> None:
                    super().__init__()
                    self.base = base
                    self.proj = torch.nn.Sequential(
                        torch.nn.Linear(in_dim, base.cfg.dim),
                        torch.nn.LayerNorm(base.cfg.dim),
                        torch.nn.SiLU(),
                    )
                    self.kp_temporal = base.kp_temporal
                    self.downsample = base.downsample
                    self.temporal = base.temporal
                    self.ctc_head = base.ctc_head
                    self.cls_attn = base.cls_attn
                    self.cls_head = base.cls_head
                    self.cfg = base.cfg

                def encode_v2(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
                    from .model import sinusoid
                    kp = self.proj(batch["keypoints_v2"].float())
                    kp = kp + self.kp_temporal(kp.transpose(1, 2)).transpose(1, 2)
                    x = self.downsample(kp.transpose(1, 2)).transpose(1, 2)
                    lengths = (batch["lengths"] + 1) // 2
                    pad = torch.arange(x.shape[1], device=x.device)[None] >= lengths[:, None]
                    x = x + sinusoid(x.shape[1], self.cfg.dim, x.device)
                    for block in self.temporal:
                        x = block(x, pad)
                    return x, pad

                def classify(self, mem: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
                    return self.base.classify(mem, pad)

            self.model = _V2Wrap(base_model, v2_dim)
            self.model.load_state_dict(state)
        else:
            self.model = base_model
            self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.tokenizer = (
            TextTokenizer.load(folder / "tokenizer.json")
            if "translation" in self.manifest["capabilities"] else None
        )

    def _isolated_decision(
        self,
        logits: np.ndarray,
        latency_ms: float,
        quality_issue: str | None = None,
        truncated: bool = False,
        min_margin: float = 0.0,
    ) -> Interpretation:
        temp = float(self.manifest.get("temperature", 1.0))
        if not np.isfinite(temp) or temp <= 0:
            temp = 1.0
        probs = _softmax((logits.astype(np.float32)) / temp)
        k = min(3, len(probs))
        top_idx = np.argsort(-probs)[:k]
        words = [self.manifest["labels"][int(i)] for i in top_idx]
        confidence = float(probs[int(top_idx[0])])
        second_p = float(probs[int(top_idx[1])]) if len(top_idx) > 1 else 0.0
        margin = round(confidence - second_p, 4)
        threshold = float(self.manifest["threshold"])
        open_cal = bool(self.manifest.get("openSetCalibrated", False))

        reason: str | None = quality_issue
        if reason is None and truncated:
            reason = "truncated_segment"
        if reason is None and confidence < threshold:
            reason = "below_threshold"
        if reason is None and min_margin > 0.0 and margin < min_margin:
            reason = "low_margin"

        if quality_issue is not None:
            return Interpretation(
                "", [], 0.0, False, "none", round(latency_ms, 1), [], 0.0, quality_issue, open_cal,
            )
        return Interpretation(
            words[0], words[:1], round(confidence, 4), reason is None, "signs",
            round(latency_ms, 1), words[1:], margin, reason, open_cal,
        )

    def interpret(self, data: dict[str, np.ndarray], truncated: bool = False) -> Interpretation:
        """data: stacked features (T, ...) as produced by features.stack."""
        started = time.perf_counter()
        if self.manifest.get("mode") == "isolated":
            q_issue = _check_input_quality(data)
            if q_issue is not None:
                return Interpretation(
                    "", [], 0.0, False, "none", round((time.perf_counter() - started) * 1000, 1),
                    [], 0.0, q_issue, bool(self.manifest.get("openSetCalibrated", False)),
                )

        if self._backend == "onnx":
            kp = np.ascontiguousarray(data["keypoints"], dtype=np.float32)[None]
            mask = np.ascontiguousarray(data["mask"], dtype=np.bool_)[None]
            lengths = np.array([len(data["mask"])], dtype=np.int64)
            logits = self._ort.run(["logits"], {"keypoints": kp, "mask": mask, "lengths": lengths})[0][0]
            return self._isolated_decision(logits, (time.perf_counter() - started) * 1000, truncated=truncated)

        import torch
        from .model import ctc_greedy

        with torch.inference_mode():
            if self.schema == FEATURE_SCHEMA_V2:
                kp_v2 = derive_v2_keypoints(data["keypoints"], data["mask"])
                batch = {
                    "keypoints_v2": torch.from_numpy(kp_v2)[None].to(self.device),
                    "lengths": torch.tensor([len(data["mask"])], device=self.device),
                }
                with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
                    memory, pad = self.model.encode_v2(batch)
                    logits = self.model.classify(memory, pad)[0].float().cpu().numpy()
                return self._isolated_decision(logits, (time.perf_counter() - started) * 1000, truncated=truncated)
            batch = {k: torch.from_numpy(v)[None].to(self.device) for k, v in data.items()}
            batch["lengths"] = torch.tensor([len(data["mask"])], device=self.device)
            with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
                memory, pad = self.model.encode(batch)
                if self.manifest.get("mode") == "isolated":  # one sign per segment
                    logits = self.model.classify(memory, pad)[0].float().cpu().numpy()
                    return self._isolated_decision(logits, (time.perf_counter() - started) * 1000, truncated=truncated)
                ids, confidence = ctc_greedy(self.model.ctc_head(memory)[0], self.manifest.get("temperature", 1.0))
                signs = [self.manifest["labels"][i] for i in ids]
                text, kind = ", ".join(signs), "signs" if signs else "none"
                if self.tokenizer:
                    tokens, confidence = self.model.beam_search(memory, pad)
                    text = self.tokenizer.decode(tokens)
                    kind = "translation" if text else "none"
            accepted = kind != "none" and confidence >= self.manifest["threshold"]
            return Interpretation(
                text, signs, round(confidence, 4), accepted, kind,
                round((time.perf_counter() - started) * 1000, 1),
            )
