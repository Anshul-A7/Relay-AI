"""Replay ALL 520 retained demo MOVs through Offline Cache vs Live SignerSession (V1 and V2).

Non-destructive: reads frozen data/include/videos/, data/cache/, models/current/, models/full/.
Writes JSONL per-clip traces + CSV summary + aggregate parity/per-class metrics to audit/replay/.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/src"))
sys.path.insert(0, str(ROOT / "backend"))

DIAGNOSTIC_11 = [
    ("hello", "MVI_0029.MOV"),
    ("how are you", "MVI_0033.MOV"),
    ("good morning", "MVI_0042.MOV"),
    ("teacher", "MVI_4457.MOV"),
    ("i", "MVI_0001.MOV"),
    ("university", "MVI_3298.MOV"),
    ("student", "MVI_4462.MOV"),
    ("you", "MVI_0015.MOV"),
    ("friend", "MVI_3826.MOV"),
    ("thank you", "MVI_0006.MOV"),
    ("happy", "MVI_5183.MOV"),
]


def _wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    centre = (p + (z * z) / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def _replay_one(args: tuple[str, str, str, str, str, int, int]) -> dict[str, Any]:
    rid, label, split, rel_video, source_id, max_side, jpeg_q = args
    from islml import features as F
    from islml.data.cache import cache_path
    from islml.data.records import Record
    from islml.perception import HolisticPerception
    from islserver.protocol import Frame
    from islserver.session import SignerSession

    vpath = ROOT / "data/include" / rel_video
    perc_path = ROOT / "models/perception/holistic_landmarker.task"
    rec = Record(id=rid, video=str(vpath), dataset="include", lane="research", source_id=source_id, split=split, label=label)
    cp = cache_path(ROOT / "data/cache", rec, 8, 8)

    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Decode frames ONCE at 15 FPS matching browser capture (max_side JPEG q=75)
    frames_jpeg: list[tuple[int, float, bytes]] = []
    idx, due = 0, 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = idx * 1000.0 / fps
        idx += 1
        if t + 1e-6 >= due:
            h, w = bgr.shape[:2]
            sc = min(1.0, float(max_side) / max(h, w))
            small = cv2.resize(bgr, (max(1, round(w * sc)), max(1, round(h * sc))))
            ok_j, enc = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
            if ok_j:
                frames_jpeg.append((len(frames_jpeg) + 1, t, enc.tobytes()))
            due = max(due + 1000.0 / F.TARGET_FPS, t)
    cap.release()

    # Run MediaPipe ONCE per clip and feed identical Landmarks/features through V1 & V2 sessions
    perc = HolisticPerception(perc_path)
    decoded_cache: list[tuple[float, np.ndarray, F.Landmarks]] = []
    try:
        for seq, t_ms, jbytes in frames_jpeg:
            bgr = cv2.imdecode(np.frombuffer(jbytes, np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lm = perc.detect(rgb, int(t_ms))
            decoded_cache.append((t_ms, rgb, lm))
    finally:
        perc.close()

    # Parity check vs cached .npz over the same frames
    parity = {"cached_frames": 0, "live_frames": len(decoded_cache), "mae_xy": None, "max_abs_xy": None}
    cached_kp: np.ndarray | None = None
    cached_mk: np.ndarray | None = None
    if cp.is_file():
        with np.load(cp) as z:
            cached_kp = z["keypoints"].astype(np.float32)
            cached_mk = z["mask"].astype(bool)
        parity["cached_frames"] = int(len(cached_kp))
        live_kp = np.stack([F.build_features(rgb, lm, 8, 8).keypoints for _, rgb, lm in decoded_cache], axis=0) if decoded_cache else np.zeros((0, 81, 4), np.float32)
        n_cmp = min(len(cached_kp), len(live_kp))
        if n_cmp > 0:
            diff = np.abs(cached_kp[:n_cmp, :, :2] - live_kp[:n_cmp, :, :2])
            parity["mae_xy"] = round(float(diff.mean()), 5)
            parity["max_abs_xy"] = round(float(diff.max()), 5)

    # Lightweight perception stub replaying the exact cached detections into SignerSession
    class _ReplayPerc:
        def __init__(self, items):
            self.items = items
            self.i = 0

        def detect(self, _rgb, _t):
            lm = self.items[self.i][2]
            self.i += 1
            return lm

        def close(self):
            pass

    def _run_mode(mode: str) -> dict[str, Any]:
        sess = SignerSession(_ReplayPerc(decoded_cache), sizes=(8, 8), segmenter_mode=mode)
        sess.partials = False
        if mode == "v1":
            sess.segmenter.pause_ms = 600
            sess.segmenter.max_ms = 5000
        jobs = []
        seg_events = []
        for (seq, t_ms, jbytes), _ in zip(frames_jpeg, decoded_cache, strict=True):
            msgs, job = sess.process(Frame(seq=seq, capture_ms=t_ms, jpeg=jbytes))
            for m in msgs:
                if m["type"] == "segment":
                    seg_events.append(m)
            if job is not None:
                jobs.append(job)
        fmsgs, fjob = sess.finish()
        for m in fmsgs:
            if m["type"] == "segment":
                seg_events.append(m)
        if fjob is not None:
            jobs.append(fjob)
        # Pick longest finalized job if multiple fired on one isolated clip
        chosen = max(jobs, key=lambda j: len(j.data["mask"])) if jobs else None
        vis_mean = 0.0
        if chosen is not None and len(chosen.data["keypoints"]) > 0:
            vis_mean = round(float((chosen.data["keypoints"][:, :, 3] > 0).mean()), 4)
        out = {
            "num_segments": len(jobs),
            "triggered": chosen is not None,
            "raw_frames": chosen.raw_frames if chosen else 0,
            "kept_start": chosen.kept_start if chosen else 0,
            "kept_end": chosen.kept_end if chosen else 0,
            "resampled_frames": len(chosen.data["mask"]) if chosen else 0,
            "duration_ms": chosen.duration_ms if chosen else 0.0,
            "truncated": chosen.truncated if chosen else False,
            "vis_mean": vis_mean,
            "reason": (seg_events[-1]["reason"] if seg_events else "no_segment"),
            "keypoints": chosen.data["keypoints"] if chosen else None,
            "mask": chosen.data["mask"] if chosen else None,
        }
        return out

    v1 = _run_mode("v1")
    v2 = _run_mode("v2")

    # Serialize via temp arrays inside worker? Faster: run ONNX right in worker or store compact float16 in memory?
    # Better: run ONNX models right here once per clip! (Fast, zero IPC bloat.)
    from islml.runtime import Interpreter
    exp_i = Interpreter(ROOT / "models/current", device="cpu")
    lite_i = Interpreter(ROOT / "models/full", device="cpu")

    def _eval(inter: Interpreter, kp, mk, trunc=False) -> dict[str, Any]:
        if kp is None or mk is None:
            return {"pred": "", "conf": 0.0, "accepted": False, "margin": 0.0, "reason": "no_segment", "correct": False}
        res = inter.interpret({"keypoints": kp, "mask": mk}, truncated=trunc)
        return {
            "pred": res.text,
            "conf": res.confidence,
            "accepted": res.accepted,
            "margin": res.margin,
            "reason": res.rejection_reason,
            "correct": res.text == label,
        }

    row = {
        "id": rid,
        "source_id": source_id,
        "label": label,
        "split": split,
        "video": rel_video,
        "fps": round(fps, 2),
        "resolution": f"{width}x{height}",
        "raw_frames": raw_frames,
        "parity": parity,
        "offline": {
            "exp": _eval(exp_i, cached_kp, cached_mk),
            "lite": _eval(lite_i, cached_kp, cached_mk),
        },
        "v1": {
            **{k: v for k, v in v1.items() if k not in ("keypoints", "mask")},
            "exp": _eval(exp_i, v1["keypoints"], v1["mask"], v1["truncated"]),
            "lite": _eval(lite_i, v1["keypoints"], v1["mask"], v1["truncated"]),
        },
        "v2": {
            **{k: v for k, v in v2.items() if k not in ("keypoints", "mask")},
            "exp": _eval(exp_i, v2["keypoints"], v2["mask"], v2["truncated"]),
            "lite": _eval(lite_i, v2["keypoints"], v2["mask"], v2["truncated"]),
        },
    }
    return row


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"total": len(rows)}
    for split in ("all", "train", "val", "test"):
        sub = rows if split == "all" else [r for r in rows if r["split"] == split]
        if not sub:
            continue
        s_out: dict[str, Any] = {"n": len(sub)}
        for mode in ("offline", "v1", "v2"):
            for m in ("exp", "lite"):
                k = sum(1 for r in sub if r[mode][m]["correct"])
                acc = sum(1 for r in sub if r[mode][m]["accepted"])
                wacc = sum(1 for r in sub if r[mode][m]["accepted"] and not r[mode][m]["correct"])
                lo, hi = _wilson_ci(k, len(sub))
                s_out[f"{mode}_{m}"] = {
                    "correct": k,
                    "n": len(sub),
                    "accuracy": round(k / len(sub), 4),
                    "ci95": [lo, hi],
                    "accepted": acc,
                    "wrong_accepted": wacc,
                    "selective_risk": round(wacc / acc, 4) if acc else 0.0,
                    "coverage": round(acc / len(sub), 4),
                }
        out[split] = s_out
    # 11-clip diagnostic check
    diag_set = set(DIAGNOSTIC_11)
    drows = [r for r in rows if (r["label"], Path(r["video"]).name) in diag_set]
    out["diagnostic_11"] = {
        "n": len(drows),
        **{
            f"{mode}_{m}": sum(1 for r in drows if r[mode][m]["correct"])
            for mode in ("offline", "v1", "v2")
            for m in ("exp", "lite")
        },
    }
    # Per-class accuracy across all 520
    per_cls = defaultdict(lambda: {"n": 0, "off_exp": 0, "v1_exp": 0, "v2_exp": 0, "off_lite": 0, "v1_lite": 0, "v2_lite": 0})
    for r in rows:
        d = per_cls[r["label"]]
        d["n"] += 1
        d["off_exp"] += int(r["offline"]["exp"]["correct"])
        d["v1_exp"] += int(r["v1"]["exp"]["correct"])
        d["v2_exp"] += int(r["v2"]["exp"]["correct"])
        d["off_lite"] += int(r["offline"]["lite"]["correct"])
        d["v1_lite"] += int(r["v1"]["lite"]["correct"])
        d["v2_lite"] += int(r["v2"]["lite"]["correct"])
    out["per_class"] = dict(sorted(per_cls.items()))
    # Parity deviation stats
    maes = [r["parity"]["mae_xy"] for r in rows if r["parity"]["mae_xy"] is not None]
    out["parity_xy"] = {
        "count": len(maes),
        "median_mae_xy": round(float(np.median(maes)), 5) if maes else None,
        "p95_mae_xy": round(float(np.percentile(maes, 95)), 5) if maes else None,
        "max_mae_xy": round(float(np.max(maes)), 5) if maes else None,
    }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-side", type=int, default=640)
    p.add_argument("--jpeg-quality", type=int, default=75)
    p.add_argument("--limit", type=int, default=0, help="0 = all 520 retained MOVs")
    p.add_argument("--out-dir", default="audit/replay")
    args = p.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mf = ROOT / "data/include/manifest.jsonl"
    jobs = []
    for line in mf.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if str(r.get("video", "")).startswith("videos/"):
            jobs.append((r["id"], r["label"], r["split"], r["video"], r["source_id"], args.max_side, args.jpeg_quality))
    if args.limit > 0:
        jobs = jobs[:args.limit]

    t0 = time.monotonic()
    print(f"Replaying {len(jobs)} retained MOV clips (workers={args.workers}, max_side={args.max_side}, jpeg_q={args.jpeg_quality})...", flush=True)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(_replay_one, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 25 == 0 or i == len(jobs):
                print(f"  replayed {i}/{len(jobs)} ({time.monotonic() - t0:.1f}s)", flush=True)

    jsonl_p = out_dir / "replay_520.jsonl"
    jsonl_p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    csv_p = out_dir / "replay_520_summary.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "id", "label", "split", "video", "raw_frames", "cached_frames", "mae_xy",
            "off_exp_ok", "off_exp_conf", "v1_exp_ok", "v1_exp_frames", "v2_exp_ok", "v2_exp_frames",
            "off_lite_ok", "off_lite_conf", "v1_lite_ok", "v1_lite_frames", "v2_lite_ok", "v2_lite_frames",
            "v2_reason", "v2_truncated",
        ])
        for r in rows:
            w.writerow([
                r["id"], r["label"], r["split"], r["video"], r["raw_frames"], r["parity"]["cached_frames"], r["parity"]["mae_xy"],
                r["offline"]["exp"]["correct"], r["offline"]["exp"]["conf"],
                r["v1"]["exp"]["correct"], r["v1"]["resampled_frames"],
                r["v2"]["exp"]["correct"], r["v2"]["resampled_frames"],
                r["offline"]["lite"]["correct"], r["offline"]["lite"]["conf"],
                r["v1"]["lite"]["correct"], r["v1"]["resampled_frames"],
                r["v2"]["lite"]["correct"], r["v2"]["resampled_frames"],
                r["v2"]["reason"], r["v2"]["truncated"],
            ])

    summary = _summarize(rows)
    sum_p = out_dir / "replay_520_metrics.json"
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE in {time.monotonic() - t0:.1f}s -> {sum_p}", flush=True)
    print("DIAGNOSTIC_11:", json.dumps(summary["diagnostic_11"]), flush=True)
    print("ALL:", json.dumps(summary["all"]), flush=True)
    print("PARITY_XY:", json.dumps(summary["parity_xy"]), flush=True)


if __name__ == "__main__":
    main()
