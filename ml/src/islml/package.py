"""Evaluate on held-out data and write a servable, hash-checked model folder."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from .data import records as R
from .data.dataset import SignDataset, collate
from .features import FEATURE_SCHEMA
from .metrics import threshold_for_false_acceptance
from .model import ModelConfig, SignModel
from .text import TextTokenizer
from .train import evaluate


def package(checkpoint: Path, manifests: list[Path], cache: Path, out: Path, name: str, version: str,
            device: str = "cpu") -> dict:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg, glosses = ModelConfig.from_dict(state["config"]), state["glosses"]
    tok_path = checkpoint.parent / "tokenizer.json"
    tokenizer = TextTokenizer.load(tok_path) if cfg.vocab_size else None
    model = SignModel(cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    records = [r for m in manifests for r in R.read(m)]
    results = {}
    for split in ("val", "test"):
        ds = SignDataset([r for r in records if r.split == split], cache, cfg.body_size, cfg.part_size,
                         glosses, tokenizer, train=False)
        if len(ds):
            results[split] = evaluate(model, DataLoader(ds, 1, collate_fn=partial(collate, max_text=64)),
                                      torch.device(device), glosses, tokenizer)
    val = results.get("val", {})
    # Threshold is chosen on validation only; test never influences it. No validation -> accept nothing.
    isolated = not tokenizer and "_cls_confidences" in val
    threshold = threshold_for_false_acceptance(
        val.get("_cls_confidences" if isolated else "_confidences", []),
        val.get("_cls_correct" if isolated else "_correct", []))
    if isolated and not val.get("_cls_confidences"):
        threshold = 0.5  # no validation clips to calibrate on
    if isolated:
        for metrics in results.values():
            metrics.pop("gloss_error_rate", None)
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "model.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, weights)
    if tokenizer:
        shutil.copy(tok_path, out / "tokenizer.json")
    has_text = bool(tokenizer) and any(r.text for r in records if r.split == "train")
    capabilities = (["gloss"] if any(r.label or r.gloss for r in records) else []) + (
        ["translation"] if has_text else [])
    report = R.split_report(records)
    manifest = {
        "name": name, "version": version, "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "lane": state["lane"], "featureSchema": FEATURE_SCHEMA, "labels": glosses, "threshold": threshold,
        "temperature": 1.0, "languages": ["en"], "capabilities": capabilities,
        "mode": "isolated" if isolated else "continuous", "parameters": sum(p.numel() for p in model.parameters()),
        "samples": {s: sum(r.split == s for r in records) for s in ("train", "val", "test")}, "config": cfg.to_dict(),
        "metrics": {s: {k: v for k, v in m.items() if not k.startswith("_")} for s, m in results.items()},
        "evaluation": {**report, "signerReviewed": False, "createdAt": time.strftime("%Y-%m-%d")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), "utf-8")
    return manifest
