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
import os
import re
import tarfile
import time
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
    r"^(?:"
    r"(?:page(?:\s+number)?|unit|chapter|section|exercise|lesson|figure|fig\.?)(?:\s+(?:no\.?\s*)?\d+)?"
    r"|new\s+words(?:\s+.{1,40})?"
    r"|blank|space|dash|comma|full\s*stop|question\s*mark"
    r"|\d+(?:\s*/\s*\d+)?"
    r"|\[[^]]{0,80}\]|<[^>]{1,80}>"
    r"|https?://\S+|www\.\S+"
    r")[\s.,:;!?-]*$",
    re.IGNORECASE,
)
_OCR_MARKUP = re.compile(
    r"(?:<\/?(?:p|div|span|br|table|tr|td|th|b|i|font)\b|\[[^]]{1,80}\]|"
    r"\b(?:page\s+number|unit\s+\d+|chapter\s+\d+|exercise\s+\d+|"
    r"lesson\s+\d+|figure\s+\d+|page\s*(?:no\.?\s*)?\d+)\b)",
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
    """Conservative caption-quality triage.

    OCR/page furniture is excluded from translation supervision. Natural-language captions
    remain weakly supervised until a Deaf ISL reviewer confirms their semantic alignment;
    this heuristic does not claim that captions are ground-truth translations.
    """
    raw = text or ""
    norm = " ".join(raw.replace("\\u00a0", " ").strip().split())
    if not norm or len(norm) < 2:
        return TextQualityRecord(raw, norm, "unusable", "empty_or_too_short", False, 0, 0.0, human_reviewed)

    words = norm.split()
    alpha = sum(ch.isalpha() for ch in norm)
    ratio = alpha / float(max(len(norm), 1))
    ocr = bool(_OCR_NOISE.fullmatch(norm) or _OCR_MARKUP.search(norm))
    if ocr:
        return TextQualityRecord(
            raw, norm, "unusable", "ocr_page_furniture_or_markup", True,
            len(words), round(ratio, 3), human_reviewed,
        )

    # High numeric/symbol density is usually a page number, slide counter, or OCR fragment.
    digit_count = sum(ch.isdigit() for ch in norm)
    symbol_count = sum(not ch.isalnum() and not ch.isspace() for ch in norm)
    if alpha < 2 or ratio < 0.35 or digit_count > max(2, alpha // 2):
        return TextQualityRecord(
            raw, norm, "unusable", "low_semantic_text_density", True,
            len(words), round(ratio, 3), human_reviewed,
        )

    if human_reviewed:
        return TextQualityRecord(
            raw, norm, "gold_reviewed", "human_verified", False,
            len(words), round(ratio, 3), True,
        )
    if len(words) < 3:
        return TextQualityRecord(
            raw, norm, "weak_auto", "short_fragment_unverified", False,
            len(words), round(ratio, 3), False,
        )
    # Natural-looking GloSL captions are still not alignment-verified: the audited
    # manifest has no gloss, signer, start/end, or source-video fields. Keep them at
    # weak_auto weight until an independent signer/linguist review establishes alignment.
    return TextQualityRecord(
        raw, norm, "weak_auto", "source_caption_alignment_unverified", False,
        len(words), round(ratio, 3), False,
    )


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
    if data.ndim != 3 or data.shape[-1] < 3:
        raise ValueError(f"Unexpected pose coordinate tensor shape: {data.shape}; expected [T, V, 3]")
    if conf.ndim != 2 or conf.shape[:2] != data.shape[:2]:
        raise ValueError(f"Pose confidence shape {conf.shape} does not match coordinates {data.shape}")
    t_raw, v, _ = data.shape
    if v != 543:
        raise ValueError(f"GloSL schema mismatch: expected 543 landmarks, received {v}")
    if t_raw <= 0:
        raise ValueError("Pose record has no frames")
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
    """Indexed GloSL reader with coalesced HTTP ranges and an optional bounded local pose cache."""

    def __init__(
        self,
        annotations_csv: Path,
        index_csv: Path,
        split: str = "train",
        *,
        revision: str = "4e73941545f5214a53d224626f277d30db663648",
        local_tar_dir: Path | None = None,
        cache_dir: Path | None = None,
        cache_max_bytes: int = 8 * (1024 ** 3),
        max_coalesce_gap: int = 64 * 1024,
        max_coalesce_bytes: int = 8 * 1024 * 1024,
        max_frames: int | None = None,
        target_stride: int = 1,
        drop_unusable: bool = True,
        limit: int = 0,
    ) -> None:
        require_lane_compatible(["glosl-isl"], "research_noncommercial")
        self.revision = revision
        self.local_tar_dir = local_tar_dir
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.cache_max_bytes = int(cache_max_bytes)
        self.max_coalesce_gap = int(max_coalesce_gap)
        self.max_coalesce_bytes = int(max_coalesce_bytes)
        self.decoder = PoseRecordDecoder(max_frames=max_frames, target_stride=target_stride)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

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
        self._cache_writes = 0

    def __len__(self) -> int:
        return len(self.records)

    def _cache_path(self, ent: IndexEntry) -> Path | None:
        if self.cache_dir is None:
            return None
        key = hashlib.sha256(f"{self.revision}:{ent.clip_id}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.pose"

    def _cache_get(self, ent: IndexEntry) -> bytes | None:
        path = self._cache_path(ent)
        if path is None or not path.is_file():
            return None
        try:
            if path.stat().st_size != ent.poses_size:
                path.unlink(missing_ok=True)
                return None
            os.utime(path, None)
            return path.read_bytes()
        except OSError:
            return None

    def _cache_put(self, ent: IndexEntry, raw: bytes) -> None:
        path = self._cache_path(ent)
        if path is None or len(raw) != ent.poses_size:
            return
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.partial")
        try:
            with tmp.open("xb") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except FileExistsError:
            tmp.unlink(missing_ok=True)
        except OSError:
            tmp.unlink(missing_ok=True)
            return

        self._cache_writes += 1
        # Bound local scratch usage without scanning the directory on every sample.
        if self.cache_max_bytes > 0 and self._cache_writes % 128 == 0:
            files = [p for p in self.cache_dir.glob("*.pose") if p.is_file()] if self.cache_dir else []
            total = sum(p.stat().st_size for p in files)
            if total > self.cache_max_bytes:
                for old in sorted(files, key=lambda p: p.stat().st_mtime):
                    if total <= self.cache_max_bytes:
                        break
                    try:
                        sz = old.stat().st_size
                        old.unlink(missing_ok=True)
                        total -= sz
                    except OSError:
                        continue

    def _local_tar_path(self, ent: IndexEntry) -> Path | None:
        if self.local_tar_dir is None:
            return None
        candidate = self.local_tar_dir / Path(ent.poses_tar).name
        return candidate if candidate.is_file() else None

    def _decode_record(
        self,
        rec: tuple[IndexEntry, TextQualityRecord, str],
        raw: bytes,
    ) -> dict[str, Any]:
        ent, qrec, vref = rec
        if len(raw) != ent.poses_size:
            raise RuntimeError(
                f"Indexed pose byte count mismatch for {ent.clip_id}: expected {ent.poses_size}, got {len(raw)}"
            )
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

    def _read_local(self, ent: IndexEntry) -> bytes | None:
        local_tar = self._local_tar_path(ent)
        if local_tar is None:
            return None
        with local_tar.open("rb") as fh:
            fh.seek(ent.poses_offset)
            raw = fh.read(ent.poses_size)
        if len(raw) != ent.poses_size:
            raise RuntimeError(f"Short local indexed read for {ent.clip_id}")
        return raw

    def __getitems__(self, indices: list[int]) -> list[dict[str, Any]]:
        """Fetch a batch with nearby indexed records coalesced into fewer HTTP Range requests."""
        if not indices:
            return []
        output: list[dict[str, Any] | None] = [None] * len(indices)
        misses: dict[str, list[tuple[int, tuple[IndexEntry, TextQualityRecord, str]]]] = {}

        for out_pos, dataset_idx in enumerate(indices):
            rec = self.records[int(dataset_idx)]
            ent = rec[0]
            raw = self._cache_get(ent)
            if raw is not None:
                output[out_pos] = self._decode_record(rec, raw)
                continue
            local = self._read_local(ent)
            if local is not None:
                self._cache_put(ent, local)
                output[out_pos] = self._decode_record(rec, local)
                continue
            misses.setdefault(ent.poses_tar, []).append((out_pos, rec))

        for tar_name, rows in misses.items():
            rows.sort(key=lambda pair: pair[1][0].poses_offset)
            groups: list[list[tuple[int, tuple[IndexEntry, TextQualityRecord, str]]]] = []
            current: list[tuple[int, tuple[IndexEntry, TextQualityRecord, str]]] = []
            cur_start = cur_end = 0
            for row in rows:
                ent = row[1][0]
                row_start, row_end = ent.poses_offset, ent.poses_offset + ent.poses_size
                can_join = (
                    current
                    and row_start >= cur_end
                    and row_start - cur_end <= self.max_coalesce_gap
                    and row_end - cur_start <= self.max_coalesce_bytes
                )
                if not can_join:
                    if current:
                        groups.append(current)
                    current = [row]
                    cur_start, cur_end = row_start, row_end
                else:
                    current.append(row)
                    cur_end = row_end
            if current:
                groups.append(current)

            url = f"https://huggingface.co/datasets/pedroodb/glosl-isl/resolve/{self.revision}/{tar_name}"
            for group in groups:
                first = group[0][1][0]
                last = group[-1][1][0]
                start = first.poses_offset
                end = last.poses_offset + last.poses_size
                if len(group) == 1:
                    block = fetch_byte_range(url, start, first.poses_size)
                else:
                    block = fetch_byte_range(url, start, end - start)
                for out_pos, rec in group:
                    ent = rec[0]
                    offset = ent.poses_offset - start
                    raw = block[offset:offset + ent.poses_size]
                    if len(raw) != ent.poses_size:
                        raise RuntimeError(f"Coalesced range split mismatch for {ent.clip_id}")
                    self._cache_put(ent, raw)
                    output[out_pos] = self._decode_record(rec, raw)

        if any(item is None for item in output):
            raise RuntimeError("Internal batch fetch error: one or more GloSL records were not decoded")
        return [item for item in output if item is not None]

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.__getitems__([i])[0]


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

    def __init__(
        self,
        manifest_jsonl: Path,
        cache_root: Path,
        split: str = "train",
        *,
        body_size: int = 8,
        part_size: int = 8,
        label_to_idx: dict[str, int] | None = None,
        allow_rgb: bool = False,
    ) -> None:
        require_lane_compatible(["include"], "research")
        if allow_rgb:
            require_video_rights("include")
        from ..data import records as R
        from ..data.cache import cache_path

        self.cache_root = Path(cache_root)
        self.body_size = int(body_size)
        self.part_size = int(part_size)
        all_recs = R.read(Path(manifest_jsonl))
        if label_to_idx is None:
            all_labels = sorted({r.label for r in all_recs if r.label})
            self.label_to_idx = {lbl: idx for idx, lbl in enumerate(all_labels)}
        else:
            self.label_to_idx = dict(label_to_idx)
        self.labels = [lbl for lbl, _ in sorted(self.label_to_idx.items(), key=lambda kv: kv[1])]
        self.items: list[tuple[Any, Path]] = []
        for r in all_recs:
            if r.split != split or not r.label or r.label not in self.label_to_idx:
                continue
            cp = cache_path(self.cache_root, r, self.body_size, self.part_size)
            if cp.is_file():
                self.items.append((r, cp))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r, cp = self.items[i]
        with np.load(cp) as npz:
            kp = np.asarray(npz["keypoints"], dtype=np.float32)
        if kp.ndim != 3 or kp.shape[1:] != (81, 4):
            raise ValueError(f"Expected legacy 81x4 INCLUDE cache for {r.id}, got {kp.shape}")
        fps = float(getattr(r, "fps", 0.0) or 25.0)
        ts = (np.arange(len(kp), dtype=np.float32) / max(fps, 1.0)).astype(np.float32)
        return {
            "id": r.id,
            "source": "include",
            "schema": SCHEMA_LEGACY_INC81,
            "pose": torch.from_numpy(kp),
            "timestamps": torch.from_numpy(ts),
            "length": int(len(kp)),
            "label": r.label,
            "label_idx": self.label_to_idx[r.label],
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


class ShardBlockResumableSampler(Sampler[int]):
    """Epoch-deterministic sampler that preserves byte locality for indexed shard training.

    It shuffles shard/block order, but keeps records inside each small offset-sorted block
    adjacent so DataLoader.__getitems__ can coalesce HTTP ranges. The consumed cursor is
    an exact position in the reconstructed epoch order.
    """

    def __init__(
        self,
        dataset: GloSLIndexedDataset,
        seed: int = 42,
        epoch: int = 0,
        consumed: int = 0,
        block_size: int = 128,
    ) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.consumed = int(consumed)
        self.block_size = max(1, int(block_size))
        if self.consumed < 0:
            raise ValueError("consumed must be non-negative")

    def _order(self) -> list[int]:
        groups: dict[str, list[int]] = {}
        for i, (entry, _, _) in enumerate(self.dataset.records):
            groups.setdefault(entry.poses_tar, []).append(i)
        g = torch.Generator().manual_seed(self.seed + self.epoch * 1009)
        shard_names = sorted(groups)
        if shard_names:
            p = torch.randperm(len(shard_names), generator=g).tolist()
            shard_names = [shard_names[j] for j in p]
        blocks: list[list[int]] = []
        for shard in shard_names:
            ids = sorted(groups[shard], key=lambda i: self.dataset.records[i][0].poses_offset)
            shard_blocks = [ids[i:i + self.block_size] for i in range(0, len(ids), self.block_size)]
            if len(shard_blocks) > 1:
                p = torch.randperm(len(shard_blocks), generator=g).tolist()
                shard_blocks = [shard_blocks[j] for j in p]
            blocks.extend(shard_blocks)
        return [idx for block in blocks for idx in block]

    def __iter__(self) -> Iterator[int]:
        return iter(self._order()[self.consumed:])

    def __len__(self) -> int:
        return max(0, len(self.dataset) - self.consumed)


def collate_glosl(
    items: list[dict[str, Any]],
    tokenizer: Any = None,
    max_label_tokens: int | None = None,
    pad_buckets: tuple[int, ...] = (128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072),
) -> dict[str, Any]:
    """Collate pose/text records with schema checks, length buckets, and EOS-safe targets."""
    if not items:
        raise ValueError("Cannot collate an empty batch")
    schemas = {x.get("schema") for x in items}
    if len(schemas) != 1:
        raise ValueError(f"Mixed pose schemas in one batch are forbidden: {sorted(map(str, schemas))}")
    lengths = torch.tensor([int(x["length"]) for x in items], dtype=torch.long)
    if torch.any(lengths <= 0):
        bad = [str(x.get("id", "?")) for x in items if int(x["length"]) <= 0]
        raise ValueError(f"Empty pose sequences in batch: {bad[:8]}")
    raw_t_max = int(lengths.max())
    valid_buckets = tuple(sorted({int(v) for v in pad_buckets if int(v) > 0}))
    t_max = next((v for v in valid_buckets if v >= raw_t_max), raw_t_max)
    v = int(items[0]["pose"].shape[1])
    if v != 543:
        raise ValueError(f"collate_glosl only accepts the 543-point GloSL schema, got V={v}")
    poses = torch.zeros((len(items), t_max, v, 4), dtype=torch.float32)
    timestamps = torch.zeros((len(items), t_max), dtype=torch.float32)
    for i, x in enumerate(items):
        if x["pose"].shape != (int(x["length"]), v, 4):
            raise ValueError(f"Malformed pose shape for {x.get('id')}: {tuple(x['pose'].shape)}")
        ln = int(x["length"])
        poses[i, :ln] = x["pose"]
        if "timestamps" in x:
            ts = x["timestamps"].float()
            if ts.shape != (ln,) or not torch.isfinite(ts).all():
                raise ValueError(f"Invalid timestamps for {x.get('id')}")
            if ln > 1 and torch.any(ts[1:] <= ts[:-1]):
                raise ValueError(f"Non-monotonic timestamps for {x.get('id')}")
            timestamps[i, :ln] = ts
        else:
            fps = float(x.get("fps", 25.0))
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {x.get('id')}: {fps}")
            timestamps[i, :ln] = torch.arange(ln, dtype=torch.float32) / fps
        if not torch.isfinite(poses[i, :ln]).all():
            raise ValueError(f"Non-finite pose coordinates for {x.get('id')}")
        if not bool((poses[i, :ln, :, 3] > 0).any()):
            raise ValueError(f"All landmarks missing in pose record {x.get('id')}")

    quality_weights = torch.tensor(
        [float(x.get("quality_weight", QUALITY_WEIGHTS.get(x["tier"], 0.0))) for x in items],
        dtype=torch.float32,
    )
    if not torch.isfinite(quality_weights).all() or torch.any(quality_weights < 0):
        raise ValueError("Quality weights must be finite and non-negative")
    if not bool((quality_weights > 0).any()):
        raise ValueError("Batch contains no records eligible for translation supervision")

    out: dict[str, Any] = {
        "ids": [x["id"] for x in items],
        "video_refs": [x.get("video_ref", "") for x in items],
        "poses": poses,
        "timestamps": timestamps,
        "lengths": lengths,
        "texts": [x["text"] for x in items],
        "tiers": [x["tier"] for x in items],
        "quality_weights": quality_weights,
        "schema": next(iter(schemas)),
        "truncated_pose_count": sum(1 for x in items if x.get("truncated", False)),
    }
    if tokenizer is not None:
        raw_ids = [list(tokenizer.encode(t, add_special_tokens=True)) for t in out["texts"]]
        overlength = [False] * len(raw_ids)
        if max_label_tokens is not None and max_label_tokens > 0:
            if max_label_tokens < 2:
                raise ValueError("max_label_tokens must be at least 2 to preserve EOS")
            eos = getattr(tokenizer, "eos_token_id", None)
            for i, seq in enumerate(raw_ids):
                if len(seq) > max_label_tokens:
                    overlength[i] = True
                    if eos is None:
                        raw_ids[i] = seq[:max_label_tokens]
                    else:
                        raw_ids[i] = seq[: max_label_tokens - 1] + [int(eos)]
                elif eos is not None and seq and seq[-1] != int(eos):
                    if max_label_tokens is not None and max_label_tokens > 0 and len(seq) >= max_label_tokens:
                        raw_ids[i] = seq[: max_label_tokens - 1] + [int(eos)]
                        overlength[i] = True
                    else:
                        raw_ids[i] = seq + [int(eos)]
        if any(not seq for seq in raw_ids):
            raise ValueError("Tokenizer produced an empty target sequence")
        l_max = max(len(seq) for seq in raw_ids)
        labels = torch.full((len(items), l_max), -100, dtype=torch.long)
        for i, seq in enumerate(raw_ids):
            labels[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        out["labels"] = labels
        out["overlength_label_count"] = sum(overlength)
    return out
