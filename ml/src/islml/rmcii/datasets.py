"""Multi-source audited datasets for RMCII (Spec Section 1.2.F).

Splits cleanly into:
- PoseRecordDecoder: decodes GloSL binary .pose into normalized [T, 543, 4] + true timestamps [T].
- classify_text_quality_v2: structured multi-signal text quality record (never bare word count!).
- GloSLIndexedDataset: reads local tar or HTTP Range 206 via index.csv; keeps video_ref isolated.
- ISignVideoPoseDataset: gated paired RGB+pose+text dataset enforcing rights lane & terms.
- IncludeIsolatedDataset: wraps frozen 81-point cache (never re-extracts or fabricates 553!).
- MultiSourceBatchSampler: ratio-controlled sampling with exact consumed-sample cursor.
"""
from __future__ import annotations

import csv
import hashlib
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from pose_format import Pose
from torch.utils.data import Dataset, Sampler

from .hf_shards import IndexEntry, fetch_byte_range, parse_glosl_index_csv
from .schemas import (
    QUALITY_WEIGHTS,
    QualityTier,
    SCHEMA_GLOSL_543,
    SCHEMA_LEGACY_INC81,
    require_lane_compatible,
    require_video_rights,
)

_OCR_NOISE = re.compile(
    r"^(page(\s+\d+)?|unit(\s+\d+)?|chapter(\s+\d+)?|section(\s+\d+)?|"
    r"exercise(\s+\d+)?|lesson(\s+\d+)?|figure(\s+\d+)?|fig\.?\s*\d*|"
    r"blank\.?|space\.?|dash\.?|comma\.?|full\s*stop\.?|question\s*mark\.?|"
    r"\d+\s*/\s*\d+|\d+|\[.*\]|www\..*|[a-z])$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextQualityRecord:
    raw_text: str
    norm_text: str
    tier: QualityTier
    reason: str
    ocr_flag: bool
    word_count: int
    alpha_ratio: float
    human_reviewed: bool = False


def classify_text_quality_v2(text: str, *, human_reviewed: bool = False) -> TextQualityRecord:
    raw = text or ""
    norm = " ".join(raw.strip().split())
    if not norm or len(norm) < 2:
        return TextQualityRecord(raw, norm, "unusable", "empty_or_too_short", False, 0, 0.0, human_reviewed)
    words = norm.split()
    alpha = sum(ch.isalpha() for ch in norm)
    ratio = alpha / float(max(len(norm), 1))
    ocr = bool(_OCR_NOISE.match(norm))
    if ocr:
        return TextQualityRecord(raw, norm, "weak_auto", "textbook_ocr_markup", True, len(words), round(ratio, 3), human_reviewed)
    if alpha < 2 or ratio < 0.35:
        return TextQualityRecord(raw, norm, "weak_auto", "low_alpha_ratio", True, len(words), round(ratio, 3), human_reviewed)
    if human_reviewed:
        return TextQualityRecord(raw, norm, "gold_reviewed", "human_verified", False, len(words), round(ratio, 3), True)
    if len(words) < 3:
        return TextQualityRecord(raw, norm, "weak_auto", "short_fragment_lt3w", False, len(words), round(ratio, 3), False)
    return TextQualityRecord(raw, norm, "silver_source", "source_caption_unverified", False, len(words), round(ratio, 3), False)


def classify_text_quality(text: str) -> QualityTier:
    """Backward-compatible helper returning only the QualityTier label."""
    return classify_text_quality_v2(text).tier


def decode_pose_bytes(
    raw: bytes,
    max_frames: int | None = None,
    target_stride: int = 1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode real GloSL .pose binary into normalized [T, 543, 4] + true timestamps [T] (NO silent truncation)."""
    pose = Pose.read(raw)
    data = np.asarray(pose.body.data.data, dtype=np.float32)
    conf = np.asarray(pose.body.confidence, dtype=np.float32)
    if data.ndim == 4:
        data = data[:, 0, :, :]
    if conf.ndim == 3:
        conf = conf[:, 0, :]
    t_raw, v, _ = data.shape
    raw_fps = float(getattr(pose.body, "fps", 0) or 25.0)
    if raw_fps <= 0 or not np.isfinite(raw_fps):
        raw_fps = 25.0
    frame_indices = np.arange(t_raw, dtype=np.int64)
    if target_stride > 1:
        data = data[::target_stride]
        conf = conf[::target_stride]
        frame_indices = frame_indices[::target_stride]
    truncated = False
    if max_frames is not None and max_frames > 0 and len(data) > max_frames:
        idx = np.linspace(0, len(data) - 1, max_frames).round().astype(np.int64)
        data = data[idx]
        conf = conf[idx]
        frame_indices = frame_indices[idx]
        truncated = True
    timestamps = (frame_indices.astype(np.float32) / raw_fps).astype(np.float32)

    finite = np.isfinite(data).all(axis=-1) & np.isfinite(conf)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.where(finite, np.clip(conf, 0.0, 1.0), 0.0)

    w = float(getattr(pose.header.dimensions, "width", 0) or 1.0)
    h = float(getattr(pose.header.dimensions, "height", 0) or 1.0)
    scale_dim = max(w, h, 1.0)
    norm_xy = data[:, :, :2].copy()
    if w > 1.0 and h > 1.0:
        norm_xy[:, :, 0] /= scale_dim
        norm_xy[:, :, 1] /= scale_dim
    if v >= 13:
        lsh, rsh = norm_xy[:, 11, :], norm_xy[:, 12, :]
        ok = (conf[:, 11] > 0.1) & (conf[:, 12] > 0.1)
        span = np.linalg.norm(lsh - rsh, axis=-1, keepdims=True)
        good = ok[:, None] & (span > 0.02)
        centre = np.where(good, 0.5 * (lsh + rsh), 0.0)
        scale = np.where(good, np.clip(span, 0.05, 1.5), 1.0)
        norm_xy = (norm_xy - centre[:, None, :]) / scale[:, None, :]
        norm_z = data[:, :, 2:3] / (scale_dim * scale[:, None, :])
    else:
        norm_z = data[:, :, 2:3] / scale_dim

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
        "fps": raw_fps,
        "timestamps": timestamps,
        "truncated": truncated,
        "mean_conf": round(float(conf.mean()), 4),
    }
    return arr, meta


class PoseRecordDecoder:
    """Thin stateful helper wrapping decode_pose_bytes with explicit schema & timestamp retention."""

    def __init__(self, max_frames: int | None = None, target_stride: int = 1) -> None:
        self.max_frames = max_frames
        self.target_stride = target_stride

    def decode(self, raw: bytes) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        arr, meta = decode_pose_bytes(raw, max_frames=self.max_frames, target_stride=self.target_stride)
        return arr, meta["timestamps"], meta


def deduplicate_cross_source(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate overlapping records across iSign / GloSL / ISLTranslate by source video + text hash."""
    seen_ids: set[str] = set()
    seen_sig: set[str] = set()
    kept: list[dict[str, Any]] = []
    dup_id = dup_sig = 0
    for r in records:
        cid = str(r.get("id", "")).strip()
        if cid and cid in seen_ids:
            dup_id += 1
            continue
        vid = str(r.get("video_ref", "")).strip()
        ntxt = " ".join(str(r.get("text", "")).lower().strip().split())
        sig = hashlib.sha1(f"{vid}::{ntxt}".encode("utf-8")).hexdigest() if (vid and ntxt) else ""
        if sig and sig in seen_sig:
            dup_sig += 1
            continue
        if cid:
            seen_ids.add(cid)
        if sig:
            seen_sig.add(sig)
        kept.append(r)
    return kept, {"removed_duplicate_ids": dup_id, "removed_video_text_dups": dup_sig, "kept": len(kept)}


def assert_video_ref_disjoint(train_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> None:
    """Enforce zero non-empty source-video overlap across splits (empty video_ref stays isolated)."""
    def _vset(rows: list[dict[str, Any]]) -> set[str]:
        return {str(r.get("video_ref", "")).strip() for r in rows if str(r.get("video_ref", "")).strip()}
    tr, dv, te = _vset(train_rows), _vset(dev_rows), _vset(test_rows)
    if (tr & dv) or (tr & te) or (dv & te):
        raise ValueError(
            f"Source video_ref leakage detected: train∩dev={len(tr & dv)}, train∩test={len(tr & te)}, dev∩test={len(dv & te)}"
        )


class GloslPoseTarDataset(Dataset):
    """Local GloSL tar shard dataset preserving native timestamps and structured quality tiers."""

    def __init__(
        self,
        tar_paths: list[Path],
        annotations_csv: Path,
        *,
        max_frames: int | None = None,
        target_stride: int = 1,
        drop_unusable: bool = True,
        limit: int = 0,
    ) -> None:
        require_lane_compatible(["glosl-isl"], "research_noncommercial")
        self.decoder = PoseRecordDecoder(max_frames=max_frames, target_stride=target_stride)
        self.ann: dict[str, dict[str, str]] = {}
        with annotations_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                self.ann[row["id"]] = row

        self.entries: list[tuple[Path, str, str, TextQualityRecord, str]] = []
        for tp in tar_paths:
            with tarfile.open(tp, "r") as tf:
                for m in tf.getmembers():
                    if not m.isfile() or not m.name.endswith(".pose"):
                        continue
                    cid = Path(m.name).stem
                    row = self.ann.get(cid)
                    if not row:
                        continue
                    qrec = classify_text_quality_v2(row.get("text") or "")
                    if drop_unusable and qrec.tier == "unusable":
                        continue
                    vref = (row.get("video_ref") or "").strip()
                    self.entries.append((tp, m.name, cid, qrec, vref))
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
        tp, mname, cid, qrec, vref = self.entries[i]
        raw = self._tar(tp).extractfile(mname).read()  # type: ignore[union-attr]
        arr, ts, meta = self.decoder.decode(raw)
        return {
            "id": cid,
            "video_ref": vref,
            "source": "glosl-isl",
            "pose": torch.from_numpy(arr),
            "timestamps": torch.from_numpy(ts),
            "fps": float(meta["fps"]),
            "length": int(arr.shape[0]),
            "text": qrec.norm_text,
            "tier": qrec.tier,
            "quality_weight": float(QUALITY_WEIGHTS.get(qrec.tier, 0.0)),
            "schema": meta["schema"],
            "truncated": bool(meta["truncated"]),
        }


class GloSLIndexedDataset(Dataset):
    """Remote HTTP Range 206 or local-shard GloSL reader driven by real index.csv offsets."""

    def __init__(
        self,
        annotations_csv: Path,
        index_csv: Path,
        split: str = "train",
        *,
        revision: str = "4e73941545f5214a53d224626f277d30db663648",
        local_tar_dir: Path | None = None,
        max_frames: int | None = None,
        target_stride: int = 1,
        drop_unusable: bool = True,
        limit: int = 0,
    ) -> None:
        require_lane_compatible(["glosl-isl"], "research_noncommercial")
        self.revision = revision
        self.local_tar_dir = local_tar_dir
        self.decoder = PoseRecordDecoder(max_frames=max_frames, target_stride=target_stride)
        idx_map = parse_glosl_index_csv(index_csv)
        self.records: list[tuple[IndexEntry, TextQualityRecord, str]] = []
        with annotations_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                if row.get("split") != split:
                    continue
                ent = idx_map.get(row["id"])
                if ent is None:
                    continue
                qrec = classify_text_quality_v2(row.get("text") or "")
                if drop_unusable and qrec.tier == "unusable":
                    continue
                self.records.append((ent, qrec, (row.get("video_ref") or "").strip()))
        if limit > 0:
            self.records = self.records[:limit]

    def __len__(self) -> int:
        return len(self.records)

    def _read_member_bytes(self, ent: IndexEntry) -> bytes:
        if self.local_tar_dir is not None:
            local_tar = self.local_tar_dir / Path(ent.poses_tar).name
            if local_tar.is_file():
                with local_tar.open("rb") as f:
                    f.seek(ent.poses_offset)
                    return f.read(ent.poses_size)
        url = f"https://huggingface.co/datasets/pedroodb/glosl-isl/resolve/{self.revision}/{ent.poses_tar}"
        return fetch_byte_range(url, ent.poses_offset, ent.poses_size)

    def __getitem__(self, i: int) -> dict[str, Any]:
        ent, qrec, vref = self.records[i]
        raw = self._read_member_bytes(ent)
        arr, ts, meta = self.decoder.decode(raw)
        return {
            "id": ent.clip_id,
            "video_ref": vref,
            "source": "glosl-isl",
            "pose": torch.from_numpy(arr),
            "timestamps": torch.from_numpy(ts),
            "fps": float(meta["fps"]),
            "length": int(arr.shape[0]),
            "text": qrec.norm_text,
            "tier": qrec.tier,
            "quality_weight": float(QUALITY_WEIGHTS.get(qrec.tier, 0.0)),
            "schema": meta["schema"],
            "truncated": bool(meta["truncated"]),
        }


class ISignVideoPoseDataset(Dataset):
    """Paired RGB+pose+text iSign dataset (gated: requires accepted HF terms + non-commercial lane)."""

    def __init__(self, manifest_jsonl: Path, *, target_lane: str = "research_noncommercial") -> None:
        require_lane_compatible(["isign"], target_lane)  # type: ignore[arg-type]
        if not manifest_jsonl.is_file():
            raise FileNotFoundError(
                f"iSign manifest missing ({manifest_jsonl}). Accept gated terms on HF and stage via cloud preflight."
            )
        import json
        self.rows = [json.loads(ln) for ln in manifest_jsonl.read_text("utf-8").splitlines() if ln.strip()]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.rows[i]


class IncludeIsolatedDataset(Dataset):
    """Read-only wrapper over frozen 81-point isl-mc-v1 cache (never fabricates 553 landmarks)."""

    def __init__(self, manifest_jsonl: Path, cache_root: Path, split: str = "train", *, allow_rgb: bool = False) -> None:
        require_lane_compatible(["include"], "research")
        if allow_rgb:
            require_video_rights("include")
        import json
        self.cache_root = cache_root
        self.rows = [
            json.loads(ln) for ln in manifest_jsonl.read_text("utf-8").splitlines()
            if ln.strip() and json.loads(ln).get("split") == split
        ]
        self.labels = sorted({r["label"] for r in self.rows})
        self.label_to_idx = {lbl: idx for idx, lbl in enumerate(self.labels)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.rows[i]
        npz = np.load(self.cache_root / r["cache"])
        kp = np.asarray(npz["keypoints"], dtype=np.float32)
        fps = float(r.get("fps") or 25.0)
        ts = (np.arange(len(kp), dtype=np.float32) / max(fps, 1.0))
        return {
            "id": r["id"],
            "source": "include",
            "schema": SCHEMA_LEGACY_INC81,
            "pose": torch.from_numpy(kp),
            "timestamps": torch.from_numpy(ts),
            "length": len(kp),
            "label_idx": self.label_to_idx[r["label"]],
        }


class ResumableIndexSampler(Sampler[int]):
    """Deterministic epoch sampler that skips ONLY actually consumed samples on resume."""

    def __init__(self, num_samples: int, seed: int = 42, epoch: int = 0, consumed: int = 0) -> None:
        self.num_samples = num_samples
        self.seed = seed
        self.epoch = epoch
        self.consumed = consumed

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 1009)
        order = torch.randperm(self.num_samples, generator=g).tolist()
        return iter(order[self.consumed:])

    def __len__(self) -> int:
        return max(0, self.num_samples - self.consumed)


def collate_glosl(
    items: list[dict[str, Any]],
    tokenizer: Any = None,
    max_label_tokens: int | None = None,
) -> dict[str, Any]:
    """Collate preserving timestamps, per-example quality weights, and tracking overlength labels."""
    lengths = torch.tensor([x["length"] for x in items], dtype=torch.long)
    t_max = int(lengths.max())
    v = items[0]["pose"].shape[1]
    poses = torch.zeros((len(items), t_max, v, 4), dtype=torch.float32)
    timestamps = torch.zeros((len(items), t_max), dtype=torch.float32)
    for i, x in enumerate(items):
        ln = x["length"]
        poses[i, :ln] = x["pose"]
        if "timestamps" in x:
            timestamps[i, :ln] = x["timestamps"]
        else:
            fps = float(x.get("fps", 25.0))
            timestamps[i, :ln] = torch.arange(ln, dtype=torch.float32) / max(fps, 1.0)
    out: dict[str, Any] = {
        "ids": [x["id"] for x in items],
        "video_refs": [x.get("video_ref", "") for x in items],
        "poses": poses,
        "timestamps": timestamps,
        "lengths": lengths,
        "texts": [x["text"] for x in items],
        "tiers": [x["tier"] for x in items],
        "quality_weights": torch.tensor([float(x.get("quality_weight", QUALITY_WEIGHTS.get(x["tier"], 0.0))) for x in items], dtype=torch.float32),
        "schema": items[0]["schema"],
        "truncated_pose_count": sum(1 for x in items if x.get("truncated", False)),
    }
    if tokenizer is not None:
        raw_ids = [tokenizer.encode(t, add_special_tokens=True) for t in out["texts"]]
        overlength = []
        if max_label_tokens is not None and max_label_tokens > 0:
            overlength = [len(seq) > max_label_tokens for seq in raw_ids]
            raw_ids = [seq[:max_label_tokens] for seq in raw_ids]
        l_max = max(len(seq) for seq in raw_ids)
        labels = torch.full((len(items), l_max), -100, dtype=torch.long)
        for i, seq in enumerate(raw_ids):
            labels[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        out["labels"] = labels
        out["overlength_label_count"] = sum(overlength)
    return out
