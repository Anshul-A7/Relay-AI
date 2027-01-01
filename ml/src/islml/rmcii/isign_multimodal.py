"""Real Exploration-Lab/iSign multimodal RGB + Pose + Text dataset, audit & dedup loader.

Supports:
- Downloading/reading iSign CSVs (`iSign_v1.1.csv`, `word-presence-dataset_v1.1.csv`,
  `word-description-dataset_v1.1.csv`) securely via HF_TOKEN env var (never logged!).
- Flexible schema inspection (auto-detects exact column names & logs schema summary).
- Cross-source deduplication against GloSL `annotations.csv` (normalized text + video ID).
- Deterministic video-ID-disjoint train/val/test splitting (all segments from a source
  video remain in the SAME split).
- Real RGB frame extraction (OpenCV, 224x224 ImageNet-normalized for DINOv2 patch_size=14)
  paired with real MediaPipe `.pose` binary (strict 543 vs 553 schema detection).
- Aspect-preserving landmark-grounded 4-region bounds via `extract_region_crops_with_bounds()`
  feeding `DINOVisualBackbone` so visual attention stays strictly inside real hand/face/body boxes.
- Genuine multi-label `word_presence` targets ONLY when backed by real CSV annotations.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tarfile
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .datasets import TextQualityRecord, classify_text_quality_v2
from .schemas import (
    SCHEMA_GLOSL_543,
    SCHEMA_HOLISTIC_553,
    extract_region_crops_with_bounds,
    require_lane_compatible,
)

ISIGN_REPO = "Exploration-Lab/iSign"
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_text_key(text: str) -> str:
    return _NON_ALNUM.sub(" ", (text or "").lower()).strip()


def _pick_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.strip().lower(): c for c in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for c in fieldnames:
        cl = c.strip().lower()
        for cand in candidates:
            if cand in cl:
                return c
    return None


def classify_isign_caption(text: str) -> tuple[float, str, str]:
    """Triage iSign English sentence quality without falsely crushing clean subtitles to 0.20.

    Returns (quality_weight, tier, reason):
      - empty/OCR/page furniture -> (0.0, 'unusable', ...)
      - short 1-2 word fragment -> (0.35, 'weak_auto', 'short_phrase')
      - clean natural sentence (>=3 words) -> (0.85, 'silver_source', 'isign_paired_sentence')
    """
    rec: TextQualityRecord = classify_text_quality_v2(text, human_reviewed=False)
    if rec.tier == "unusable":
        return 0.0, "unusable", rec.reason
    if rec.word_count < 3:
        return 0.35, "weak_auto", "short_isign_fragment"
    return 0.85, "silver_source", "isign_paired_sentence"


def download_isign_metadata(out_dir: Path, *, token: str | None = None) -> dict[str, Path]:
    """Download iSign metadata CSVs only (small, fast, token never logged)."""
    from huggingface_hub import hf_hub_download

    tok = token or os.environ.get("HF_TOKEN") or None
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname in ("iSign_v1.1.csv", "word-presence-dataset_v1.1.csv", "word-description-dataset_v1.1.csv"):
        try:
            p = hf_hub_download(ISIGN_REPO, fname, repo_type="dataset", token=tok)
            dst = out_dir / fname
            if not dst.is_file() or dst.stat().st_size != Path(p).stat().st_size:
                dst.write_bytes(Path(p).read_bytes())
            paths[fname] = dst
        except Exception as exc:
            if fname == "iSign_v1.1.csv":
                raise RuntimeError(f"Failed to download required {fname} from {ISIGN_REPO}: {type(exc).__name__}") from exc
    return paths


def reassemble_and_extract_split_parts(
    part_paths: list[Path],
    dest_dir: Path,
    *,
    remove_combined: bool = True,
) -> Path:
    """Safely concatenate split archive parts (aa, ab, ...) and extract zip/tar(.gz) once."""
    marker = dest_dir / ".extracted_ok"
    if marker.is_file():
        return dest_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    combined = dest_dir.parent / (dest_dir.name + ".combined_archive")
    if not combined.is_file():
        tmp = combined.with_suffix(".tmp")
        with tmp.open("wb") as out:
            for pp in sorted(part_paths):
                with pp.open("rb") as inp:
                    while chunk := inp.read(4 << 20):
                        out.write(chunk)
        tmp.replace(combined)
    # Detect archive type by magic bytes (zip vs tar vs gzip-tar)
    head = combined.open("rb").read(8)
    if head[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(combined) as zf:
            for member in zf.namelist():
                target = (dest_dir / member).resolve()
                target.relative_to(dest_dir.resolve())  # block zip-slip
            zf.extractall(dest_dir)
    else:
        with tarfile.open(combined, "r:*") as tf:
            for member in tf.getmembers():
                target = (dest_dir / member.name).resolve()
                target.relative_to(dest_dir.resolve())  # block tar-slip
            tf.extractall(dest_dir)
    marker.write_text("ok\n", encoding="utf-8")
    if remove_combined:
        combined.unlink(missing_ok=True)
    return dest_dir


def _index_media_files(root: Path | None, exts: tuple[str, ...]) -> dict[str, Path]:
    if root is None or not root.is_dir():
        return {}
    out: dict[str, Path] = {}
    ext_set = {e.lower() for e in exts}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in ext_set:
            out[p.stem] = p
            out[p.name] = p
    return out


def _deterministic_split(video_group: str, val_frac: float = 0.1, test_frac: float = 0.1) -> str:
    h = int(hashlib.sha256(video_group.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
    if h < test_frac:
        return "test"
    if h < test_frac + val_frac:
        return "val"
    return "train"


def load_glosl_text_set(annotations_csv: Path | None) -> set[str]:
    if annotations_csv is None or not annotations_csv.is_file():
        return set()
    seen: set[str] = set()
    with annotations_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = list(reader.fieldnames or [])
        tcol = _pick_col(fnames, ("text", "sentence", "translation", "caption", "english"))
        if not tcol:
            return seen
        for row in reader:
            k = normalize_text_key(row.get(tcol, ""))
            if len(k) >= 6:
                seen.add(k)
    return seen


def build_word_presence_map(
    word_csv: Path | None,
    *,
    max_vocab: int = 1000,
    min_freq: int = 5,
) -> tuple[dict[str, list[str]], list[str]]:
    """Parse real `word-presence-dataset_v1.1.csv` into {uid_or_text: [words...]} + vocabulary."""
    if word_csv is None or not word_csv.is_file():
        return {}, []
    counts: Counter[str] = Counter()
    raw_map: dict[str, set[str]] = {}
    with word_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = list(reader.fieldnames or [])
        id_col = _pick_col(fnames, ("uid", "id", "video_id", "vid"))
        word_col = _pick_col(fnames, ("word", "words", "gloss", "label", "sign", "keyword"))
        present_col = _pick_col(fnames, ("present", "presence", "label_bin", "is_present"))
        if not word_col:
            return {}, []
        for row in reader:
            if present_col is not None:
                pv = str(row.get(present_col, "")).strip().lower()
                if pv in ("0", "false", "no", ""):
                    continue
            rid = str(row.get(id_col, "")).strip() if id_col else ""
            if not rid:
                continue
            w_raw = str(row.get(word_col, "")).strip().lower()
            words = [w.strip() for w in re.split(r"[,;|]+", w_raw) if w.strip()]
            for w in words:
                counts[w] += 1
                raw_map.setdefault(rid, set()).add(w)
    vocab = [w for w, c in counts.most_common(max_vocab) if c >= min_freq]
    vset = set(vocab)
    filtered = {k: sorted(v & vset) for k, v in raw_map.items() if (v & vset)}
    return filtered, vocab


def build_isign_audit_manifest(
    isign_csv: Path,
    out_manifest_jsonl: Path,
    *,
    video_dir: Path | None = None,
    pose_dir: Path | None = None,
    word_presence_csv: Path | None = None,
    glosl_annotations_csv: Path | None = None,
    max_vocab: int = 1000,
    min_word_freq: int = 5,
    require_media: bool = False,
) -> dict[str, Any]:
    """Audit real iSign CSV, deduplicate against GloSL, split video-ID-disjoint, write manifest + vocab."""
    require_lane_compatible(["isign"], "research_noncommercial")
    vid_idx = _index_media_files(video_dir, (".mp4", ".mov", ".webm", ".avi", ".mkv"))
    pose_idx = _index_media_files(pose_dir, (".pose", ".npy", ".npz"))
    glosl_texts = load_glosl_text_set(glosl_annotations_csv)
    wp_map, word_vocab = build_word_presence_map(word_presence_csv, max_vocab=max_vocab, min_freq=min_word_freq)

    with isign_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        fnames = list(reader.fieldnames or [])
        uid_col = _pick_col(fnames, ("uid", "id", "segment_id", "clip_id"))
        vid_col = _pick_col(fnames, ("video_id", "vid", "source_video", "youtube_id"))
        txt_col = _pick_col(fnames, ("text", "sentence", "translation", "english", "caption"))
        split_col = _pick_col(fnames, ("split", "subset", "partition"))
        if not txt_col:
            raise ValueError(f"Could not detect text column in {isign_csv}; columns={fnames}")

        kept: list[dict[str, Any]] = []
        stats: Counter[str] = Counter()
        split_counts: Counter[str] = Counter()
        tier_counts: Counter[str] = Counter()
        seen_uids: set[str] = set()
        vid_splits: dict[str, str] = {}

        for row_i, row in enumerate(reader):
            stats["total_rows"] += 1
            raw_txt = str(row.get(txt_col, "") or "").strip()
            qw, tier, reason = classify_isign_caption(raw_txt)
            if qw <= 0.0:
                stats["dropped_unusable_text"] += 1
                continue

            uid = str(row.get(uid_col, "") or "").strip() if uid_col else f"isign_{row_i:07d}"
            if uid in seen_uids:
                stats["dropped_duplicate_uid"] += 1
                continue
            seen_uids.add(uid)

            vgroup = (str(row.get(vid_col, "") or "").strip() if vid_col else "") or uid.rsplit("-", 1)[0].rsplit("_", 1)[0]
            # Guarantee video-ID disjoint splits: once a source video gets a split, keep all its segments there!
            if vgroup in vid_splits:
                split = vid_splits[vgroup]
            else:
                raw_sp = str(row.get(split_col, "") or "").strip().lower() if split_col else ""
                if raw_sp in ("train", "val", "dev", "test"):
                    split = "val" if raw_sp == "dev" else raw_sp
                else:
                    split = _deterministic_split(vgroup)
                vid_splits[vgroup] = split

            norm_k = normalize_text_key(raw_txt)
            glosl_dup = norm_k in glosl_texts and len(norm_k) >= 6
            if glosl_dup:
                stats["overlaps_glosl_text"] += 1

            vpath = vid_idx.get(uid) or vid_idx.get(f"{uid}.mp4") or vid_idx.get(vgroup)
            ppath = pose_idx.get(uid) or pose_idx.get(f"{uid}.pose") or pose_idx.get(vgroup)
            if vpath is not None:
                stats["has_video"] += 1
            if ppath is not None:
                stats["has_pose"] += 1
            if vpath is not None and ppath is not None:
                stats["has_both_rgb_and_pose"] += 1
            if require_media and vpath is None and ppath is None:
                stats["dropped_missing_media"] += 1
                continue

            words = wp_map.get(uid) or wp_map.get(vgroup) or []
            if words:
                stats["has_word_presence"] += 1
            split_counts[split] += 1
            tier_counts[tier] += 1
            kept.append({
                "id": uid,
                "video_id": vgroup,
                "source": "isign",
                "split": split,
                "text": raw_txt,
                "quality_weight": qw,
                "tier": tier,
                "reason": reason,
                "overlaps_glosl_text": glosl_dup,
                "video_path": str(vpath) if vpath is not None else "",
                "pose_path": str(ppath) if ppath is not None else "",
                "words": words,
            })

    out_manifest_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_manifest_jsonl.open("w", encoding="utf-8") as out:
        for r in kept:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")

    vocab_path = out_manifest_jsonl.parent / "word_vocab.json"
    vocab_path.write_text(json.dumps(word_vocab, indent=2), encoding="utf-8")

    report = {
        "source_csv": str(isign_csv),
        "columns": fnames,
        "detected_columns": {"uid": uid_col, "video_id": vid_col, "text": txt_col, "split": split_col},
        "kept_rows": len(kept),
        "unique_video_groups": len(vid_splits),
        "splits": dict(split_counts),
        "tiers": dict(tier_counts),
        "word_vocab_size": len(word_vocab),
        "stats": dict(stats),
        "manifest_jsonl": str(out_manifest_jsonl),
        "word_vocab_json": str(vocab_path),
    }
    (out_manifest_jsonl.parent / "isign_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _load_pose_file(path: Path) -> tuple[np.ndarray, str, np.ndarray, float, tuple[int, int]]:
    """Decode real `.pose` (or cached `.npz`/`.npy`) preserving exact 543 vs 553 schema."""
    if path.suffix.lower() == ".pose":
        from pose_format import Pose
        pose = Pose.read(path.read_bytes())
        data = np.asarray(pose.body.data.data, dtype=np.float32)
        conf = np.asarray(pose.body.confidence, dtype=np.float32)
        if data.ndim == 4:
            data = data[:, 0, :, :]
        if conf.ndim == 3:
            conf = conf[:, 0, :]
        fps = float(getattr(pose.body, "fps", 0) or 25.0)
        if fps <= 0 or not np.isfinite(fps):
            fps = 25.0
        w = int(getattr(pose.header.dimensions, "width", 0) or 1)
        h = int(getattr(pose.header.dimensions, "height", 0) or 1)
        raw_t, v = int(data.shape[0]), int(data.shape[1])
        if v == 553:
            schema = SCHEMA_HOLISTIC_553
        elif v == 543:
            schema = SCHEMA_GLOSL_543
        else:
            raise ValueError(f"Unsupported iSign pose landmark count V={v}; expected 543 or 553")
        finite = np.isfinite(data).all(axis=-1) & np.isfinite(conf)
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
        conf = np.where(finite, np.clip(np.nan_to_num(conf, nan=0.0), 0.0, 1.0), 0.0)
        # Keep image-normalized [0..1] copy for region cropping, and torso-normalized copy for pose graph!
        xy_norm = data[:, :, :2].copy()
        if w > 1 and h > 1:
            xy_norm[:, :, 0] /= float(w)
            xy_norm[:, :, 1] /= float(h)
        lm_img = np.concatenate([xy_norm, data[:, :, 2:3], conf[:, :, None]], axis=-1).astype(np.float32)
        # Shoulder-centered scale-invariant coords for pose graph
        scale_dim = float(max(w, h, 1))
        pxy = data[:, :, :2].copy()
        if w > 1 and h > 1:
            pxy /= scale_dim
        lsh, rsh = pxy[:, 11, :], pxy[:, 12, :]
        ok = (conf[:, 11] > 0.1) & (conf[:, 12] > 0.1)
        span = np.linalg.norm(lsh - rsh, axis=-1, keepdims=True)
        good = ok[:, None] & (span > 0.02)
        centre = np.where(good, 0.5 * (lsh + rsh), 0.0)
        scale = np.where(good, np.clip(span, 0.05, 1.5), 1.0)
        pxy = (pxy - centre[:, None, :]) / scale[:, None, :]
        pz = data[:, :, 2:3] / (scale_dim * scale[:, None, :])
        arr = np.concatenate([pxy, pz, conf[:, :, None]], axis=-1)
        arr = (np.clip(arr, -8.0, 8.0) * (conf[:, :, None] > 0.0)).astype(np.float32)
        return arr, schema, lm_img, fps, (w, h)
    arr = np.load(path)
    if isinstance(arr, np.lib.npyio.NpzFile):
        kp = np.asarray(arr["pose"] if "pose" in arr else arr["keypoints"], dtype=np.float32)
    else:
        kp = np.asarray(arr, dtype=np.float32)
    v = int(kp.shape[1])
    if v == 553:
        schema = SCHEMA_HOLISTIC_553
    elif v == 543:
        schema = SCHEMA_GLOSL_543
    else:
        raise ValueError(f"Unsupported pose landmark count V={v}")
    return kp, schema, kp, 25.0, (224, 224)


def _sample_video_frames(
    video_path: Path,
    max_frames: int,
    image_size: int = 224,
) -> tuple[np.ndarray, np.ndarray, float, tuple[int, int]]:
    """Decode up to `max_frames` evenly spaced RGB frames [T, 3, H, W] (ImageNet-normalized)."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps <= 0 or not np.isfinite(fps):
        fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or image_size)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or image_size)

    raw_frames: list[np.ndarray] = []
    frame_indices: list[int] = []
    if total > 0:
        picks = np.linspace(0, total - 1, min(total, max_frames)).round().astype(int).tolist()
        for idx in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, bgr = cap.read()
            if ok and bgr is not None:
                raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                frame_indices.append(idx)
    else:
        idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            frame_indices.append(idx)
            idx += 1
        if len(raw_frames) > max_frames:
            sel = np.linspace(0, len(raw_frames) - 1, max_frames).round().astype(int).tolist()
            raw_frames = [raw_frames[i] for i in sel]
            frame_indices = [frame_indices[i] for i in sel]
    cap.release()
    if not raw_frames:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")

    resized = np.stack([cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_AREA) for f in raw_frames], axis=0)
    norm = ((resized.astype(np.float32) / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(norm, (0, 3, 1, 2)).astype(np.float32)
    ts = (np.asarray(frame_indices, dtype=np.float32) / fps).astype(np.float32)
    return chw, ts, fps, (w, h)


@dataclass
class MultimodalSampleConfig:
    max_rgb_frames: int = 16
    image_size: int = 224
    use_rgb: bool = True
    use_pose: bool = True


class ISignMultimodalDataset(Dataset):
    """Real paired RGB + landmark-grounded bounds + holistic pose + English + word-presence dataset."""

    def __init__(
        self,
        manifest_jsonl: Path,
        split: str = "train",
        *,
        word_vocab: list[str] | None = None,
        sample_cfg: MultimodalSampleConfig | None = None,
        limit: int = 0,
    ) -> None:
        require_lane_compatible(["isign"], "research_noncommercial")
        self.cfg = sample_cfg or MultimodalSampleConfig()
        self.word_vocab = list(word_vocab or [])
        self.word_to_idx = {w: i for i, w in enumerate(self.word_vocab)}
        rows: list[dict[str, Any]] = []
        for ln in manifest_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("split") != split:
                continue
            if self.cfg.use_rgb and not self.cfg.use_pose and not r.get("video_path"):
                continue
            if not r.get("video_path") and not r.get("pose_path"):
                continue
            rows.append(r)
        if limit > 0:
            rows = rows[:limit]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.rows[i]
        vpath = Path(r["video_path"]) if r.get("video_path") else None
        ppath = Path(r["pose_path"]) if r.get("pose_path") else None

        rgb_chw: np.ndarray | None = None
        rgb_ts: np.ndarray | None = None
        fps = 25.0
        dims = (self.cfg.image_size, self.cfg.image_size)
        if self.cfg.use_rgb and vpath is not None and vpath.is_file():
            try:
                rgb_chw, rgb_ts, fps, dims = _sample_video_frames(vpath, self.cfg.max_rgb_frames, self.cfg.image_size)
            except Exception:
                rgb_chw = None

        pose_arr: np.ndarray | None = None
        pose_schema = SCHEMA_GLOSL_543
        lm_img: np.ndarray | None = None
        if self.cfg.use_pose and ppath is not None and ppath.is_file():
            try:
                pose_arr, pose_schema, lm_img, p_fps, p_dims = _load_pose_file(ppath)
                fps = p_fps
                if rgb_chw is None:
                    dims = p_dims
            except Exception:
                pose_arr = None

        if rgb_chw is None and pose_arr is None:
            raise RuntimeError(f"iSign record {r['id']} has neither decodable RGB nor pose")

        # Align sequence length cleanly to sampled RGB frames when both exist
        if rgb_chw is not None and pose_arr is not None:
            t_len = int(rgb_chw.shape[0])
            p_idx = np.linspace(0, pose_arr.shape[0] - 1, t_len).round().astype(int)
            pose_aligned = pose_arr[p_idx]
            lm_aligned = lm_img[p_idx] if lm_img is not None else None
            ts = rgb_ts if rgb_ts is not None else (np.arange(t_len, dtype=np.float32) / fps)
        elif rgb_chw is not None:
            t_len = int(rgb_chw.shape[0])
            pose_aligned = None
            lm_aligned = None
            ts = rgb_ts if rgb_ts is not None else (np.arange(t_len, dtype=np.float32) / fps)
        else:
            assert pose_arr is not None
            t_len = min(int(pose_arr.shape[0]), self.cfg.max_rgb_frames * 4)
            p_idx = np.linspace(0, pose_arr.shape[0] - 1, t_len).round().astype(int)
            pose_aligned = pose_arr[p_idx]
            lm_aligned = lm_img[p_idx] if lm_img is not None else None
            ts = (p_idx.astype(np.float32) / max(fps, 1.0)).astype(np.float32)

        # Compute genuine aspect-preserving landmark-grounded bounds for DINOv2 ROI attention!
        norm_bounds = np.zeros((t_len, 4, 4), dtype=np.float32)
        region_mask = np.zeros((t_len, 4), dtype=bool)
        if rgb_chw is not None and lm_aligned is not None:
            dummy_img = np.zeros((self.cfg.image_size, self.cfg.image_size, 3), dtype=np.uint8)
            for ti in range(t_len):
                try:
                    _, m, bnd = extract_region_crops_with_bounds(
                        dummy_img, lm_aligned[ti], pose_schema, frame_dimensions=dims, crop_size=32,
                    )
                    region_mask[ti] = m
                    norm_bounds[ti] = bnd
                except Exception:
                    pass

        wp = np.zeros((len(self.word_vocab),), dtype=np.float32)
        has_wp = False
        for w in r.get("words", []):
            idx = self.word_to_idx.get(w)
            if idx is not None:
                wp[idx] = 1.0
                has_wp = True

        return {
            "id": r["id"],
            "source": "isign",
            "schema": pose_schema,
            "length": int(t_len),
            "timestamps": torch.from_numpy(ts.astype(np.float32)),
            "rgb_frames": torch.from_numpy(rgb_chw) if rgb_chw is not None else None,
            "has_rgb": rgb_chw is not None,
            "norm_bounds": torch.from_numpy(norm_bounds),
            "region_crop_mask": torch.from_numpy(region_mask),
            "pose": torch.from_numpy(pose_aligned) if pose_aligned is not None else None,
            "has_pose": pose_aligned is not None,
            "text": str(r["text"]),
            "tier": str(r.get("tier", "silver_source")),
            "quality_weight": float(r.get("quality_weight", 0.85)),
            "word_presence": torch.from_numpy(wp) if self.word_vocab else None,
            "has_word_presence": has_wp,
        }


def collate_multimodal(
    items: list[dict[str, Any]],
    *,
    tokenizer: Any = None,
    max_label_tokens: int = 128,
    image_size: int = 224,
) -> dict[str, Any]:
    """Collate heterogeneous multimodal batches (RGB+pose, RGB-only, or pose-only)."""
    if not items:
        raise ValueError("Empty multimodal batch")
    b = len(items)
    lengths = torch.tensor([int(x["length"]) for x in items], dtype=torch.long)
    t_max = int(lengths.max())
    any_rgb = any(x.get("rgb_frames") is not None for x in items)
    any_pose = any(x.get("pose") is not None for x in items)

    rgb_frames: torch.Tensor | None = None
    rgb_mask = torch.zeros((b, t_max), dtype=torch.bool)
    norm_bounds = torch.zeros((b, t_max, 4, 4), dtype=torch.float32)
    region_mask = torch.zeros((b, t_max, 4), dtype=torch.bool)
    if any_rgb:
        first_rgb = next(x["rgb_frames"] for x in items if x.get("rgb_frames") is not None)
        c, h, w = first_rgb.shape[1:]
        rgb_frames = torch.zeros((b, t_max, c, h, w), dtype=torch.float32)
        for i, x in enumerate(items):
            ln = int(x["length"])
            if x.get("rgb_frames") is not None:
                rgb_frames[i, :ln] = x["rgb_frames"]
                rgb_mask[i, :ln] = True
                if x.get("norm_bounds") is not None:
                    norm_bounds[i, :ln] = x["norm_bounds"]
                if x.get("region_crop_mask") is not None:
                    region_mask[i, :ln] = x["region_crop_mask"]

    poses: torch.Tensor | None = None
    pose_schema = SCHEMA_GLOSL_543
    if any_pose:
        pose_items = [x for x in items if x.get("pose") is not None]
        schemas = {x["schema"] for x in pose_items}
        if len(schemas) != 1:
            raise ValueError(f"Mixed pose schemas in one multimodal batch forbidden: {sorted(schemas)}")
        pose_schema = next(iter(schemas))
        v = int(pose_items[0]["pose"].shape[1])
        poses = torch.zeros((b, t_max, v, 4), dtype=torch.float32)
        for i, x in enumerate(items):
            if x.get("pose") is not None:
                ln = int(x["length"])
                poses[i, :ln] = x["pose"]

    timestamps = torch.zeros((b, t_max), dtype=torch.float32)
    for i, x in enumerate(items):
        ln = int(x["length"])
        timestamps[i, :ln] = x["timestamps"]

    qw = torch.tensor([float(x.get("quality_weight", 0.20)) for x in items], dtype=torch.float32)
    out: dict[str, Any] = {
        "ids": [x["id"] for x in items],
        "sources": [x.get("source", "isign") for x in items],
        "texts": [x["text"] for x in items],
        "tiers": [x.get("tier", "silver_source") for x in items],
        "quality_weights": qw,
        "lengths": lengths,
        "timestamps": timestamps,
        "rgb_frames": rgb_frames,
        "rgb_mask": rgb_mask,
        "norm_bounds": norm_bounds,
        "region_crop_mask": region_mask,
        "poses": poses,
        "pose_schema": pose_schema,
    }
    if any(x.get("word_presence") is not None for x in items):
        first_wp = next(x["word_presence"] for x in items if x.get("word_presence") is not None)
        wp_t = torch.zeros((b, first_wp.shape[0]), dtype=torch.float32)
        wp_m = torch.zeros((b,), dtype=torch.bool)
        for i, x in enumerate(items):
            if x.get("word_presence") is not None and x.get("has_word_presence", False):
                wp_t[i] = x["word_presence"]
                wp_m[i] = True
        out["word_presence"] = wp_t
        out["has_word_presence"] = wp_m

    if tokenizer is not None:
        eos = getattr(tokenizer, "eos_token_id", None)
        raw_ids = []
        for t in out["texts"]:
            seq = list(tokenizer.encode(t, add_special_tokens=True))
            if len(seq) > max_label_tokens:
                seq = seq[: max_label_tokens - 1] + ([int(eos)] if eos is not None else seq[max_label_tokens - 1 : max_label_tokens])
            elif eos is not None and seq and seq[-1] != int(eos):
                seq = seq + [int(eos)]
            raw_ids.append(seq)
        l_max = max(len(s) for s in raw_ids)
        labels = torch.full((b, l_max), -100, dtype=torch.long)
        for i, s in enumerate(raw_ids):
            labels[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        out["labels"] = labels
    return out
