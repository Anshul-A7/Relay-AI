"""Video -> cached multi-cue features (.npz), using the same code as the server."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from .. import features as F
from ..perception import HolisticPerception
from .records import Record


def cache_path(cache: Path, record: Record, body: int, part: int) -> Path:
    key = f"{F.FEATURE_SCHEMA}|{body}|{part}|{record.video}"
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
            make: Callable[[Path], HolisticPerception] = HolisticPerception) -> list[str]:
    """Returns ids that failed. Already-cached videos are skipped."""
    cache.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, record in enumerate(records):
        out = cache_path(cache, record, body, part)
        if out.exists():
            continue
        frames, times = read_video(record.video)
        if len(frames) < 4:
            failed.append(record.id)
            continue
        perception = make(perception_model)
        try:
            feats = [F.build_features(f, perception.detect(f, int(t)), body, part)
                     for f, t in zip(frames, times, strict=True)]
        finally:
            perception.close()
        data = F.stack(feats)
        data["keypoints"] = data["keypoints"].astype(np.float16)
        tmp = out.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(out)
        print(f"[{i + 1}/{len(records)}] {record.id}: {len(frames)} frames")
    return failed
