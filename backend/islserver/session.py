"""One signer's stream. Pure of networking so it can be tested directly.

Supports both Segmenter (V1 baseline/rollback) and SegmenterV2 (hysteresis, static-hold
preservation, visibility gating, preroll/tail trimming, explicit truncation & trace).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np

from islml import features as F

from .protocol import Frame
from .segmenter import Segmenter, framing_hint
from .segmenter_v2 import SegmenterV2, SegmentTrace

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
    truncated: bool = False
    raw_frames: int = 0
    kept_start: int = 0
    kept_end: int = 0
    duration_ms: float = 0.0
    resampled_indices: list[int] = field(default_factory=list)
    rejection_reason: str | None = None


def _points(part: np.ndarray | None, idx: tuple[int, ...] | None = None) -> list[list[float]]:
    if part is None:
        return []
    chosen = part if idx is None else part[list(idx)]
    return [[round(float(x), 3), round(float(y), 3)] for x, y in chosen[:, :2]]


class SignerSession:
    def __init__(
        self,
        perception: Perception,
        sizes: tuple[int, int] = (160, 112),
        segmenter_mode: str = "v1",
    ) -> None:
        self.perception = perception
        self.body_size, self.part_size = sizes
        self.segmenter_mode = segmenter_mode.lower()
        self.segmenter: Segmenter | SegmenterV2 = (
            SegmenterV2() if self.segmenter_mode == "v2" else Segmenter()
        )
        self.preroll: deque[tuple[float, F.FrameFeatures]] = deque(maxlen=12 if self.segmenter_mode == "v2" else 6)
        self._preroll_added = 0
        self.buffer: list[tuple[float, F.FrameFeatures]] = []
        self.segment_id = 0
        self.last_capture = -1.0
        self._since_partial = 0
        self.partials = True
        self.traces: list[SegmentTrace] = []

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
            self._preroll_added = len(self.preroll)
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
        elif event in ("end", "end_truncated"):
            truncated = event == "end_truncated"
            reason = "max_duration_truncated" if truncated else "pause"
            if isinstance(self.segmenter, SegmenterV2) and not truncated and self.segmenter._rest_since_ms is not None:
                reason = "hands_at_rest"
            self.buffer.append(item)
            messages.append(self._segment("ended", reason, truncated=truncated))
            job = self._job(final=True, truncated=truncated, reason=reason)
            self.buffer = []
            self._preroll_added = 0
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
        message = self._segment("ended", "manual", truncated=False)
        job = self._job(final=True, truncated=False, reason="manual")
        self.segmenter.reset()
        self.buffer = []
        self._preroll_added = 0
        return [message], job

    def discard(self) -> None:
        self.segmenter.reset()
        self.buffer = []
        self.preroll.clear()
        self._preroll_added = 0

    def _segment(self, state: str, reason: str, truncated: bool = False) -> dict[str, Any]:
        duration = self.buffer[-1][0] - self.buffer[0][0] if self.buffer else 0
        msg: dict[str, Any] = {
            "type": "segment", "id": self.segment_id, "state": state, "reason": reason,
            "frames": len(self.buffer), "durationMs": round(duration),
        }
        if truncated:
            msg["truncated"] = True
        return msg

    def _job(self, final: bool, truncated: bool = False, reason: str = "pause") -> Job | None:
        raw_n = len(self.buffer)
        if raw_n < 6:
            return None
        start_i, end_i = 0, raw_n
        preroll_drop = 0
        tail_drop = 0
        if isinstance(self.segmenter, SegmenterV2):
            start_i, end_i = self.segmenter.trim_bounds(raw_n, self._preroll_added)
            preroll_drop = start_i
            tail_drop = max(0, raw_n - end_i)
        sliced = self.buffer[start_i:end_i]
        if len(sliced) < 4:
            return None
        duration = float(sliced[-1][0] - sliced[0][0]) if len(sliced) > 1 else 0.0
        if isinstance(self.segmenter, SegmenterV2) and final and duration < self.segmenter.min_duration_ms:
            self.traces.append(SegmentTrace(
                segment_id=self.segment_id, onset_ms=sliced[0][0], offset_ms=sliced[-1][0],
                last_active_ms=self.segmenter._last_active_ms, raw_frames=raw_n,
                kept_start_idx=start_i, kept_end_idx=end_i,
                preroll_dropped=preroll_drop, tail_dropped=tail_drop,
                truncated=truncated, reason="too_short",
                transitions=list(self.segmenter._transitions),
            ))
            return None
        keep = F.resample_indices([t for t, _ in sliced])
        if final and isinstance(self.segmenter, SegmenterV2):
            self.traces.append(SegmentTrace(
                segment_id=self.segment_id, onset_ms=sliced[0][0], offset_ms=sliced[-1][0],
                last_active_ms=self.segmenter._last_active_ms, raw_frames=raw_n,
                kept_start_idx=start_i, kept_end_idx=end_i,
                preroll_dropped=preroll_drop, tail_dropped=tail_drop,
                truncated=truncated, reason=reason,
                transitions=list(self.segmenter._transitions),
            ))
        return Job(
            segment_id=self.segment_id,
            final=final,
            data=F.stack([sliced[i][1] for i in keep]),
            truncated=truncated,
            raw_frames=raw_n,
            kept_start=start_i,
            kept_end=end_i,
            duration_ms=round(duration, 1),
            resampled_indices=[int(i) for i in keep],
        )
