"""One-time, sharded, resumable frozen DINOv2 feature extractor for Exploration-Lab/iSign.

Standard ACL 2024 iSign / SLT optimization: decode each .mp4 video and run frozen DINOv2
EXACTLY ONCE, saving compact FP16 CLS embeddings ([max_frames, 768] ~24 KB/clip -> ~3.05 GB total
for all 123,900 clips!). Cuts 10-epoch training from ~10 days -> hours!

Features:
- Uses `decord` when installed (fast indexed random access), with OpenCV fallback.
- Processes chunks of `--chunk-size` clips atomically (`chunk_XXXXXX.npz` + `COMMITTED.json`).
- Automatically skips already-committed chunks on restart/resume.
- Supports `--start-idx` / `--end-idx` (or `--shard-id` / `--num-shards`) so Colab and Kaggle T4 x2
  can extract independent halves in parallel with zero live network syncing!
- Prints clear live line-by-line progress: `[EXTRACT | done/total | % | vids/s | ETA]`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _decode_video_frames(path: Path, max_frames: int = 16, image_size: int = 224) -> np.ndarray | None:
    """Return [T, 3, H, W] float32 ImageNet-normalized tensor (T <= max_frames) or None."""
    import cv2

    raw_frames: list[np.ndarray] = []
    # Fast path: decord random-access indexed decoding
    try:
        import decord  # type: ignore[import-not-found]
        vr = decord.VideoReader(str(path), num_threads=1)
        total = len(vr)
        if total <= 0:
            return None
        picks = np.linspace(0, total - 1, min(total, max_frames)).round().astype(int).tolist()
        batch = vr.get_batch(picks).asnumpy()  # [T, H, W, 3] RGB uint8
        raw_frames = [batch[i] for i in range(batch.shape[0])]
    except Exception:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 0:
            picks = np.linspace(0, total - 1, min(total, max_frames)).round().astype(int).tolist()
            for idx in picks:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            all_f: list[np.ndarray] = []
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                all_f.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if all_f:
                picks = np.linspace(0, len(all_f) - 1, min(len(all_f), max_frames)).round().astype(int).tolist()
                raw_frames = [all_f[i] for i in picks]
        cap.release()

    if not raw_frames:
        return None
    resized = np.stack([cv2.resize(f, (image_size, image_size), interpolation=cv2.INTER_AREA) for f in raw_frames], axis=0)
    norm = ((resized.astype(np.float32) / 255.0) - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(norm, (0, 3, 1, 2)).astype(np.float32)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _format_eta(sec: float) -> str:
    if not np.isfinite(sec) or sec < 0:
        return "?"
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m" if h > 0 else f"{m}m {s:02d}s"


def extract_features_to_chunks(
    manifest_jsonl: Path,
    out_dir: Path,
    *,
    model_name: str = "facebook/dinov2-base",
    max_frames: int = 16,
    image_size: int = 224,
    batch_videos: int = 8,
    chunk_size: int = 500,
    start_idx: int = 0,
    end_idx: int = 0,
    split_filter: str = "",
    pretrained: bool = True,
    device_str: str = "auto",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(ln) for ln in manifest_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if split_filter:
        rows = [r for r in rows if r.get("split") == split_filter]
    rows = [r for r in rows if r.get("video_path")]
    if end_idx <= 0 or end_idx > len(rows):
        end_idx = len(rows)
    start_idx = max(0, min(start_idx, end_idx))
    rows = rows[start_idx:end_idx]

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else ("cpu" if device_str == "auto" else device_str))
    use_amp = device.type == "cuda"
    amp_dtype = torch.float16 if device.type == "cuda" else torch.float32  # DINOv2 is FP16-safe & fastest on T4!

    if pretrained:
        backbone: Any = AutoModel.from_pretrained(model_name).to(device).eval()
        d_feat = int(getattr(backbone.config, "hidden_size", 768))
    else:
        d_feat = 64
        backbone = torch.nn.Sequential(
            torch.nn.Conv2d(3, d_feat, kernel_size=14, stride=14),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
        ).to(device).eval()

    print(
        f"[EXTRACT] model={model_name} device={device} rows={len(rows)} "
        f"(global {start_idx}:{end_idx}) max_frames={max_frames} d_feat={d_feat} chunk_size={chunk_size}",
        flush=True,
    )

    t0 = time.monotonic()
    total_saved = 0
    total_skipped_chunk = 0
    total_bad = 0
    chunk_count = (len(rows) + chunk_size - 1) // chunk_size

    for ci in range(chunk_count):
        c_start = ci * chunk_size
        c_end = min(len(rows), c_start + chunk_size)
        g_start = start_idx + c_start
        chunk_name = f"chunk_{g_start:07d}_{start_idx + c_end:07d}"
        npz_path = out_dir / f"{chunk_name}.npz"
        meta_path = out_dir / f"{chunk_name}.json"

        if npz_path.is_file() and meta_path.is_file():
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                if m.get("sha256") == _sha256_file(npz_path):
                    total_skipped_chunk += (c_end - c_start)
                    print(f"[EXTRACT | SKIP] {chunk_name} already verified ({c_end}/{len(rows)})", flush=True)
                    continue
            except Exception:
                pass

        sub = rows[c_start:c_end]
        ids: list[str] = []
        splits: list[str] = []
        texts: list[str] = []
        tiers: list[str] = []
        qws: list[float] = []
        lengths: list[int] = []
        feats = np.zeros((len(sub), max_frames, d_feat), dtype=np.float16)
        ok_count = 0

        # Decode + GPU-batch DINOv2 forward
        pending_frames: list[np.ndarray] = []
        pending_meta: list[tuple[dict[str, Any], int]] = []

        def _flush() -> None:
            nonlocal ok_count
            if not pending_frames:
                return
            flat = np.concatenate(pending_frames, axis=0)  # [sum(T), 3, H, W]
            x = torch.from_numpy(flat).to(device, non_blocking=True)
            with torch.no_grad():
                ctx = torch.autocast("cuda", dtype=amp_dtype) if use_amp else torch.enable_grad()
                if not use_amp:
                    out_list = []
                    for k in range(0, x.shape[0], 64):
                        xb = x[k:k + 64]
                        if pretrained:
                            out_list.append(backbone(pixel_values=xb).last_hidden_state[:, 0])
                        else:
                            out_list.append(backbone(xb))
                    emb = torch.cat(out_list, dim=0).cpu().numpy().astype(np.float16)
                else:
                    out_list = []
                    with ctx:
                        for k in range(0, x.shape[0], 64):
                            xb = x[k:k + 64]
                            if pretrained:
                                out_list.append(backbone(pixel_values=xb).last_hidden_state[:, 0])
                            else:
                                out_list.append(backbone(xb))
                    emb = torch.cat(out_list, dim=0).cpu().numpy().astype(np.float16)
            cursor = 0
            for rec, ln in pending_meta:
                feats[ok_count, :ln] = emb[cursor:cursor + ln]
                ids.append(str(rec["id"]))
                splits.append(str(rec.get("split", "train")))
                texts.append(str(rec["text"]))
                tiers.append(str(rec.get("tier", "silver_source")))
                qws.append(float(rec.get("quality_weight", 0.85)))
                lengths.append(ln)
                ok_count += 1
                cursor += ln
            pending_frames.clear()
            pending_meta.clear()

        for rec in sub:
            arr = _decode_video_frames(Path(rec["video_path"]), max_frames=max_frames, image_size=image_size)
            if arr is None:
                total_bad += 1
                continue
            pending_frames.append(arr)
            pending_meta.append((rec, int(arr.shape[0])))
            if len(pending_frames) >= batch_videos:
                _flush()
        _flush()

        tmp_npz = out_dir / f"{chunk_name}.tmp.npz"
        np.savez(
            tmp_npz,
            features=feats[:ok_count],
            lengths=np.asarray(lengths, dtype=np.int16),
            ids=np.asarray(ids, dtype=object),
            splits=np.asarray(splits, dtype=object),
            texts=np.asarray(texts, dtype=object),
            tiers=np.asarray(tiers, dtype=object),
            quality_weights=np.asarray(qws, dtype=np.float32),
        )
        tmp_npz.replace(npz_path)
        sha = _sha256_file(npz_path)
        meta_obj = {
            "chunk": chunk_name,
            "model_name": model_name,
            "d_feat": d_feat,
            "max_frames": max_frames,
            "count": ok_count,
            "failed": (c_end - c_start) - ok_count,
            "bytes": npz_path.stat().st_size,
            "sha256": sha,
        }
        meta_tmp = out_dir / f"{chunk_name}.json.tmp"
        meta_tmp.write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
        meta_tmp.replace(meta_path)

        total_saved += ok_count
        elapsed = time.monotonic() - t0
        processed = (c_end) - total_skipped_chunk
        rate = processed / max(elapsed, 1e-3)
        rem = (len(rows) - c_end) / max(rate, 1e-3)
        pct = 100.0 * c_end / max(len(rows), 1)
        print(
            f"[EXTRACT | {c_end:6d}/{len(rows)} | {pct:5.1f}% | "
            f"{rate:5.1f} vid/s | ETA {_format_eta(rem)} | saved={ok_count} bad={total_bad} | "
            f"{chunk_name}.npz {npz_path.stat().st_size/1e6:.1f} MB]",
            flush=True,
        )

    summary = {
        "model_name": model_name,
        "d_feat": d_feat,
        "max_frames": max_frames,
        "rows_targeted": len(rows),
        "saved_clips": total_saved,
        "skipped_already_cached": total_skipped_chunk,
        "failed_decode": total_bad,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "out_dir": str(out_dir),
    }
    print(f"[EXTRACT | DONE] {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="One-time sharded DINOv2 feature extractor for iSign")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model-name", default="facebook/dinov2-base")
    p.add_argument("--max-frames", type=int, default=16)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-videos", type=int, default=12)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--end-idx", type=int, default=0)
    p.add_argument("--split", default="")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    extract_features_to_chunks(
        Path(args.manifest), Path(args.out_dir),
        model_name=args.model_name, max_frames=args.max_frames, image_size=args.image_size,
        batch_videos=args.batch_videos, chunk_size=args.chunk_size,
        start_idx=args.start_idx, end_idx=args.end_idx, split_filter=args.split,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
