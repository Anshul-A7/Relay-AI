"""One signer's stream. Pure of networking so it can be tested directly."""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

from islml import features as F

from .protocol import Frame
from .segmenter import Segmenter, framing_hint

MAX_SIDE = 1280
PARTIAL_EVERY = 30  # frames of new signing between provisional results


class Perception(Protocol):
    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> F.Landmarks: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Job:
    segment_id: int
    final: bool
    data: dict[str, np.ndarray]


def _points(part: np.ndarray | None, idx: tuple[int, ...] | None = None) -> list[list[float]]:
    if part is None:
        return []
    chosen = part if idx is None else part[list(idx)]
    return [[round(float(x), 3), round(float(y), 3)] for x, y in chosen[:, :2]]


class SignerSession:
    def __init__(self, perception: Perception, sizes: tuple[int, int] = (160, 112)) -> None:
        self.perception = perception
        self.body_size, self.part_size = sizes
        self.segmenter = Segmenter()
        self.preroll: deque[tuple[float, F.FrameFeatures]] = deque(maxlen=6)
        self.buffer: list[tuple[float, F.FrameFeatures]] = []
        self.segment_id = 0
        self.last_capture = -1.0
        self._since_partial = 0
        self.partials = True

    def process(self, frame: Frame) -> tuple[list[dict[str, Any]], Job | None]:
        if frame.capture_ms <= self.last_capture:
            return [], None  # stale or duplicated
        self.last_capture = frame.capture_ms
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or max(bgr.shape[:2]) > MAX_SIDE:
            return [{"type": "error", "code": "bad_frame", "message": "Unreadable or oversized frame",
                     "recoverable": True}], None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        lm = self.perception.detect(rgb, int(frame.capture_ms))
        feats = F.build_features(rgb, lm, self.body_size, self.part_size)
        t2 = time.perf_counter()

        event = self.segmenter.update(frame.capture_ms, feats.keypoints)
        messages: list[dict[str, Any]] = []
        job: Job | None = None
        item = (frame.capture_ms, feats)
        if event == "start":
            self.segment_id += 1
            self.buffer = [*self.preroll, item]
            self.preroll.clear()
            self._since_partial = 0
            messages.append(self._segment("started", "motion"))
        elif self.segmenter.signing:
            self.buffer.append(item)
            self._since_partial += 1
            if self.partials and self._since_partial >= PARTIAL_EVERY:
                self._since_partial = 0
                job = self._job(final=False)
        elif event == "end":
            messages.append(self._segment("ended", "pause"))
            job = self._job(final=True)
            self.buffer = []
        else:
            self.preroll.append(item)

        h, w = rgb.shape[:2]
        messages.insert(0, {
            "type": "frame", "seq": frame.seq, "captureMs": frame.capture_ms,
            "activity": "signing" if self.segmenter.signing else "idle",
            "hint": framing_hint(lm, float(rgb[::8, ::8].mean())),
            "points": {"pose": _points(lm.pose, F.POSE_IDX), "leftHand": _points(lm.left_hand),
                       "rightHand": _points(lm.right_hand), "face": _points(lm.face, F.FACE_IDX)},
            "boxes": dict(zip(("leftHand", "rightHand", "face"), F.hand_boxes(lm, w, h), strict=True)),
            "timing": {"decodeMs": round((t1 - t0) * 1000, 1), "perceiveMs": round((t2 - t1) * 1000, 1)},
        })
        return messages, job

    def finish(self) -> tuple[list[dict[str, Any]], Job | None]:
        """The signer pressed Done."""
        if not self.segmenter.signing or not self.buffer:
            return [], None
        self.segmenter.reset()
        message = self._segment("ended", "manual")
        job = self._job(final=True)
        self.buffer = []
        return [message], job

    def discard(self) -> None:
        self.segmenter.reset()
        self.buffer = []
        self.preroll.clear()

    def _segment(self, state: str, reason: str) -> dict[str, Any]:
        duration = self.buffer[-1][0] - self.buffer[0][0] if self.buffer else 0
        return {"type": "segment", "id": self.segment_id, "state": state, "reason": reason,
                "frames": len(self.buffer), "durationMs": round(duration)}

    def _job(self, final: bool) -> Job | None:
        if len(self.buffer) < 6:
            return None
        keep = F.resample_indices([t for t, _ in self.buffer])
        return Job(self.segment_id, final, F.stack([self.buffer[i][1] for i in keep]))
