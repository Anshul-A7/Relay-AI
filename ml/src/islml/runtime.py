"""Load a packaged model (PyTorch or slim ONNX Runtime) and interpret one phrase."""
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


@dataclass(frozen=True)
class Interpretation:
    text: str
    signs: list[str]
    confidence: float
    accepted: bool
    kind: str  # "translation" | "signs" | "none"
    latency_ms: float = field(default=0.0)
    alternatives: list[str] = field(default_factory=list)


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


class Interpreter:
    def __init__(self, folder: Path, device: str = "auto") -> None:
        self.manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        if self.manifest["featureSchema"] != FEATURE_SCHEMA:
            raise ValueError(f"model uses features {self.manifest['featureSchema']}, server {FEATURE_SCHEMA}")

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
        self.cfg = ModelConfig.from_dict(self.manifest["config"])
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        self.model = SignModel(self.cfg)
        self.model.load_state_dict(load_file(weights))
        self.model.to(self.device).eval()
        self.tokenizer = (
            TextTokenizer.load(folder / "tokenizer.json")
            if "translation" in self.manifest["capabilities"] else None
        )

    def interpret(self, data: dict[str, np.ndarray]) -> Interpretation:
        """data: stacked features (T, ...) as produced by features.stack."""
        started = time.perf_counter()
        if self._backend == "onnx":
            kp = np.ascontiguousarray(data["keypoints"], dtype=np.float32)[None]
            mask = np.ascontiguousarray(data["mask"], dtype=np.bool_)[None]
            lengths = np.array([len(data["mask"])], dtype=np.int64)
            logits = self._ort.run(["logits"], {"keypoints": kp, "mask": mask, "lengths": lengths})[0][0]
            probs = _softmax(logits.astype(np.float32))
            k = min(3, len(probs))
            top_idx = np.argsort(-probs)[:k]
            words = [self.manifest["labels"][int(i)] for i in top_idx]
            confidence = float(probs[int(top_idx[0])])
            return Interpretation(
                words[0], words[:1], round(confidence, 4),
                confidence >= self.manifest["threshold"], "signs",
                round((time.perf_counter() - started) * 1000, 1), words[1:],
            )

        import torch
        from .model import ctc_greedy

        with torch.inference_mode():
            batch = {k: torch.from_numpy(v)[None].to(self.device) for k, v in data.items()}
            batch["lengths"] = torch.tensor([len(data["mask"])], device=self.device)
            with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
                memory, pad = self.model.encode(batch)
                if self.manifest.get("mode") == "isolated":  # one sign per segment
                    scores = self.model.classify(memory, pad)[0].float().softmax(-1)
                    top = scores.topk(min(3, len(scores)))
                    words = [self.manifest["labels"][i] for i in top.indices.tolist()]
                    confidence = float(top.values[0])
                    return Interpretation(
                        words[0], words[:1], round(confidence, 4),
                        confidence >= self.manifest["threshold"], "signs",
                        round((time.perf_counter() - started) * 1000, 1), words[1:],
                    )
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
