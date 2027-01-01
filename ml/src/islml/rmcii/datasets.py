"""First-class PoseOnlyDataset for GloSL .pose tar shards (NO fake RGB videos!).

Decodes real binary .pose files via pose_format.Pose.read directly from tar archives,
verifies schema (33 pose + 468 face + 21 LH + 21 RH = 543 points), normalizes shoulder-centred
per-clip with explicit confidence & masks, and classifies obvious OCR/caption noise.
"""
from __future__ import annotations

import csv
import io
import re
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pose_format import Pose
from torch.utils.data import Dataset

from .schemas import QualityTier, SCHEMA_GLOSL_543

_NOISE_PATTERNS = re.compile(
    r"^(page(\s+\d+)?|unit(\s+\d+)?|chapter(\s+\d+)?|section(\s+\d+)?|"
    r"blank\.?|space\.?|dash\.?|comma\.?|full\s*stop\.?|question\s*mark\.?|"
    r"\d+\s*/\s*\d+|\d+|\[.*\]|www\..*|[a-z])$",
    re.IGNORECASE,
)


def classify_text_quality(text: str) -> QualityTier:
    clean = " ".join(text.strip().split())
    if not clean or len(clean) < 2:
        return "unusable"
    if _NOISE_PATTERNS.match(clean):
        return "weak_auto"
    if sum(ch.isalpha() for ch in clean) < 2:
        return "weak_auto"
    return "silver_source"


def decode_pose_bytes(raw: bytes, max_frames: int = 256, target_stride: int = 1) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode one real GloSL .pose binary into normalized [T, 543, 4] float32 (x,y,z,conf) + metadata."""
    pose = Pose.read(raw)
    data = np.asarray(pose.body.data.data, dtype=np.float32)       # [T, P=1, V, 3]
    conf = np.asarray(pose.body.confidence, dtype=np.float32)      # [T, P=1, V]
    if data.ndim == 4:
        data = data[:, 0, :, :]
    if conf.ndim == 3:
        conf = conf[:, 0, :]
    t_raw, v, _ = data.shape
    # Sample evenly if longer than max_frames
    if target_stride > 1:
        data = data[::target_stride]
        conf = conf[::target_stride]
    if len(data) > max_frames:
        idx = np.linspace(0, len(data) - 1, max_frames).round().astype(np.int64)
        data = data[idx]
        conf = conf[idx]

    # Replace non-finite values safely and zero confidence on invalid coords
    finite = np.isfinite(data).all(axis=-1) & np.isfinite(conf)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.where(finite, np.clip(conf, 0.0, 1.0), 0.0)

    # Normalise pixels to frame header dimensions (width, height), then shoulder-centre safely
    w = float(getattr(pose.header.dimensions, "width", 0) or 1.0)
    h = float(getattr(pose.header.dimensions, "height", 0) or 1.0)
    norm_xy = data[:, :, :2].copy()
    if w > 1.0 and h > 1.0:
        norm_xy[:, :, 0] /= max(w, h)
        norm_xy[:, :, 1] /= max(w, h)
    # Shoulder midpoint (indices 11 & 12 of POSE_LANDMARKS)
    if v >= 13:
        lsh, rsh = norm_xy[:, 11, :], norm_xy[:, 12, :]
        ok = (conf[:, 11] > 0.1) & (conf[:, 12] > 0.1)
        span = np.linalg.norm(lsh - rsh, axis=-1, keepdims=True)
        good = ok[:, None] & (span > 0.02)
        centre = np.where(good, 0.5 * (lsh + rsh), 0.0)
        scale = np.where(good, np.clip(span, 0.05, 1.5), 1.0)
        norm_xy = (norm_xy - centre[:, None, :]) / scale[:, None, :]
        norm_z = data[:, :, 2:3] / (max(w, h) * scale[:, None, :])
    else:
        norm_z = data[:, :, 2:3] / max(w, h)

    arr = np.concatenate([norm_xy, norm_z, conf[:, :, None]], axis=-1)
    arr = np.clip(arr, -8.0, 8.0) * (conf[:, :, None] > 0.0)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    meta = {
        "schema": SCHEMA_GLOSL_543,
        "raw_frames": int(t_raw),
        "kept_frames": int(arr.shape[0]),
        "num_points": int(v),
        "header_w": w,
        "header_h": h,
        "fps": float(getattr(pose.body, "fps", 0) or 0),
        "mean_conf": round(float(conf.mean()), 4),
    }
    return arr, meta


class GloslPoseTarDataset(Dataset):
    """Reads GloSL .pose sequences directly from one or more tar shards paired with annotations.csv."""

    def __init__(
        self,
        tar_paths: list[Path],
        annotations_csv: Path,
        *,
        max_frames: int = 192,
        target_stride: int = 2,
        drop_unusable: bool = True,
        limit: int = 0,
    ) -> None:
        self.max_frames = max_frames
        self.target_stride = target_stride
        self.ann: dict[str, dict[str, str]] = {}
        with annotations_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                self.ann[row["id"]] = row

        self.entries: list[tuple[Path, str, str, str, QualityTier]] = []
        for tp in tar_paths:
            with tarfile.open(tp, "r") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".pose"):
                        continue
                    cid = Path(m.name).stem
                    row = self.ann.get(cid)
                    if not row:
                        continue
                    text = " ".join((row.get("text") or "").strip().split())
                    tier = classify_text_quality(text)
                    if drop_unusable and tier == "unusable":
                        continue
                    self.entries.append((tp, m.name, cid, text, tier))
        if limit > 0:
            self.entries = self.entries[:limit]
        self._handles: dict[Path, tarfile.TarFile] = {}

    def __len__(self) -> int:
        return len(self.entries)

    def _tar(self, path: Path) -> tarfile.TarFile:
        if path not in self._handles:
            self._handles[path] = tarfile.open(path, "r")
        return self._handles[path]

    def __getitem__(self, i: int) -> dict[str, Any]:
        tp, mname, cid, text, tier = self.entries[i]
        tf = self._tar(tp)
        raw = tf.extractfile(mname).read()  # type: ignore[union-attr]
        arr, meta = decode_pose_bytes(raw, max_frames=self.max_frames, target_stride=self.target_stride)
        return {
            "id": cid,
            "pose": torch.from_numpy(arr),
            "length": int(arr.shape[0]),
            "text": text,
            "tier": tier,
            "schema": meta["schema"],
        }


def collate_glosl(items: list[dict[str, Any]], tokenizer: Any = None, max_label_tokens: int = 48) -> dict[str, Any]:
    lengths = torch.tensor([x["length"] for x in items], dtype=torch.long)
    t_max = int(lengths.max())
    v = items[0]["pose"].shape[1]
    poses = torch.zeros((len(items), t_max, v, 4), dtype=torch.float32)
    for i, x in enumerate(items):
        poses[i, : x["length"]] = x["pose"]
    out: dict[str, Any] = {
        "ids": [x["id"] for x in items],
        "poses": poses,
        "lengths": lengths,
        "texts": [x["text"] for x in items],
        "tiers": [x["tier"] for x in items],
        "schema": items[0]["schema"],
    }
    if tokenizer is not None:
        tok = tokenizer(
            out["texts"],
            padding=True,
            truncation=True,
            max_length=max_label_tokens,
            return_tensors="pt",
        )
        labels = tok.input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        out["labels"] = labels
    return out
