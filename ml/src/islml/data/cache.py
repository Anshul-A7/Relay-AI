"""Video -> cached multi-cue features (.npz), using the same code as the server."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .. import features as F
from ..perception import HolisticPerception
from .records import Record


def cache_path(cache: Path, record: Record, body: int, part: int) -> Path:
    key = f"{F.FEATURE_SCHEMA}|{body}|{part}|{record.id}"  # by id, so a cache can move between machines
    return cache / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.npz"


def read_video(path: str) -> tuple[list[np.ndarray], list[float]]:
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS)
    bad_fps = not 1 <= fps <= 120  # browser WebM often reports nonsense; use per-frame timestamps then
    frames: list[np.ndarray] = []
    times: list[float] = []
    index, due = 0, 0.0
    while len(frames) < F.MAX_FRAMES:
        ok, frame = capture.read()
        if not ok:
            break
        t = capture.get(cv2.CAP_PROP_POS_MSEC) if bad_fps else index * 1000 / fps
        index += 1
        if t + 1e-6 >= due:
            h, w = frame.shape[:2]
            if max(h, w) > 960:
                frame = cv2.resize(frame, None, fx=960 / max(h, w), fy=960 / max(h, w))
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            times.append(t)
            due = max(due + 1000 / F.TARGET_FPS, t)
    capture.release()
    return frames, times


def extract(records: list[Record], cache: Path, perception_model: Path, body: int, part: int,
            make: Callable[[Path], HolisticPerception] = HolisticPerception, save_video: bool = True,
            workers: int = 1) -> list[str]:
    """Returns ids that failed. Already-cached videos are skipped."""
    cache.mkdir(parents=True, exist_ok=True)
    todo = [r for r in records if not cache_path(cache, r, body, part).exists()]
    jobs = [(r.id, r.video, cache_path(cache, r, body, part), perception_model, body, part, make, save_video)
            for r in todo]
    failed: list[str] = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(_extract_one, jobs, chunksize=2)
            for i, (rid, ok) in enumerate(results, 1):
                failed += [] if ok else [rid]
                if i % 50 == 0 or i == len(jobs):
                    print(f"  features {i}/{len(jobs)}", flush=True)
    else:
        for i, job in enumerate(jobs, 1):
            rid, ok = _extract_one(job)
            failed += [] if ok else [rid]
            if i % 50 == 0 or i == len(jobs):
                print(f"  features {i}/{len(jobs)}", flush=True)
    return failed


def _extract_one(job: tuple) -> tuple[str, bool]:
    rid, video, out, perception_model, body, part, make, save_video = job
    try:
        frames, times = read_video(video)
        if len(frames) < 4:
            return rid, False
        perception = make(perception_model)
        try:
            feats = [F.build_features(f, perception.detect(f, int(t)), body, part)
                     for f, t in zip(frames, times, strict=True)]
        finally:
            perception.close()
        data = F.stack(feats)
        data["keypoints"] = data["keypoints"].astype(np.float16)
        if not save_video:
            data = {"keypoints": data["keypoints"], "mask": data["mask"]}
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(out)
        return rid, True
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        print(f"  skipped {rid}: {exc}", flush=True)
        return rid, False
