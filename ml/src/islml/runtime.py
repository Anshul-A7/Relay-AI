"""Load a packaged model and interpret one phrase."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from .features import FEATURE_SCHEMA
from .model import ModelConfig, SignModel, ctc_greedy
from .text import TextTokenizer


@dataclass(frozen=True)
class Interpretation:
    text: str
    signs: list[str]
    confidence: float
    accepted: bool
    kind: str  # "translation" | "signs" | "none"
    latency_ms: float = field(default=0.0)
    alternatives: list[str] = field(default_factory=list)


class Interpreter:
    def __init__(self, folder: Path, device: str = "auto") -> None:
        self.manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        weights = folder / "model.safetensors"
        if self.manifest["featureSchema"] != FEATURE_SCHEMA:
            raise ValueError(f"model uses features {self.manifest['featureSchema']}, server {FEATURE_SCHEMA}")
        digest = hashlib.sha256()
        with weights.open("rb") as fh:
            while chunk := fh.read(1 << 22):
                digest.update(chunk)
        if digest.hexdigest() != self.manifest["sha256"]:
            raise ValueError("model weights do not match the manifest hash")
        self.cfg = ModelConfig.from_dict(self.manifest["config"])
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   "cpu" if device == "auto" else device)
        self.model = SignModel(self.cfg)
        self.model.load_state_dict(load_file(weights))
        self.model.to(self.device).eval()
        self.tokenizer = (TextTokenizer.load(folder / "tokenizer.json")
                          if "translation" in self.manifest["capabilities"] else None)

    @torch.inference_mode()
    def interpret(self, data: dict[str, np.ndarray]) -> Interpretation:
        """data: stacked features (T, ...) as produced by features.stack."""
        started = time.perf_counter()
        batch = {k: torch.from_numpy(v)[None].to(self.device) for k, v in data.items()}
        batch["lengths"] = torch.tensor([len(data["mask"])], device=self.device)
        with torch.autocast(self.device.type, torch.float16, enabled=self.device.type == "cuda"):
            memory, pad = self.model.encode(batch)
            if self.manifest.get("mode") == "isolated":  # one sign per segment
                scores = self.model.classify(memory, pad)[0].float().softmax(-1)
                top = scores.topk(min(3, len(scores)))
                words = [self.manifest["labels"][i] for i in top.indices.tolist()]
                confidence = float(top.values[0])
                return Interpretation(words[0], words[:1], round(confidence, 4),
                                      confidence >= self.manifest["threshold"], "signs",
                                      round((time.perf_counter() - started) * 1000, 1), words[1:])
            ids, confidence = ctc_greedy(self.model.ctc_head(memory)[0], self.manifest.get("temperature", 1.0))
            signs = [self.manifest["labels"][i] for i in ids]
            text, kind = ", ".join(signs), "signs" if signs else "none"
            if self.tokenizer:
                tokens, confidence = self.model.beam_search(memory, pad)
                text = self.tokenizer.decode(tokens)
                kind = "translation" if text else "none"
        accepted = kind != "none" and confidence >= self.manifest["threshold"]
        return Interpretation(text, signs, round(confidence, 4), accepted, kind,
                              round((time.perf_counter() - started) * 1000, 1))
