"""SegmenterV2: Hysteresis, visibility gating, static-hold preservation, preroll/tail trimming, truncation flag.

NOTE: Engineered capture heuristic (NOT a learned sign-boundary detector).
Keeps Segmenter (V1) untouched in segmenter.py for immediate rollback.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from islml.features import POSE_IDX

LEFT = slice(len(POSE_IDX), len(POSE_IDX) + 21)
RIGHT = slice(len(POSE_IDX) + 21, len(POSE_IDX) + 42)
L_SH, R_SH = 7, 8


@dataclass
class SegmentTrace:
    segment_id: int
    onset_ms: float
    offset_ms: float
    last_active_ms: float
    raw_frames: int
    kept_start_idx: int
    kept_end_idx: int
    preroll_dropped: int
    tail_dropped: int
    truncated: bool
    reason: str
    transitions: list[tuple[float, str, str]] = field(default_factory=list)


@dataclass
class SegmenterV2:
    """Hysteresis activity detector preserving static holds and full sign envelopes."""

    # Hysteresis thresholds (shoulder widths / second)
    start_speed: float = 0.25
    stop_speed: float = 0.10
    min_active_frames: int = 1
    # Envelope-preserving bounds derived from INCLUDE cache distribution (20..92 frames @ 15 FPS = 1.33s..6.13s)
    pause_ms: float = 1300.0
    rest_end_ms: float = 1000.0
    min_duration_ms: float = 400.0
    max_duration_ms: float = 7000.0
    # Spatial signing envelope (normalised shoulder-centred y; +y is downward)
    rest_y: float = 1.75
    hold_y: float = 1.75
    min_pose_vis: float = 0.25
    # Trimming caps (INCLUDE clips include raise-from-rest onset and return-to-rest offset)
    preroll_keep: int = 12
    postroll_keep: int = 10

    signing: bool = False
    truncated: bool = False
    _streak: int = 0
    _onset_ms: float = 0.0
    _last_active_ms: float = 0.0
    _rest_since_ms: float | None = None
    _previous: tuple[float, list[np.ndarray | None]] | None = None
    _transitions: list[tuple[float, str, str]] = field(default_factory=list)
    _activity_history: list[bool] = field(default_factory=list)
    _present_history: list[bool] = field(default_factory=list)

    def _quality_ok(self, keypoints: np.ndarray) -> bool:
        if keypoints.ndim != 2 or keypoints.shape[0] < len(POSE_IDX) + 42:
            return False
        if not np.isfinite(keypoints).all():
            return False
        pose = keypoints[:len(POSE_IDX)]
        if not np.any(pose[:, :3]):
            return False
        vis_ok = max(float(pose[L_SH, 3]), float(pose[R_SH, 3])) >= self.min_pose_vis
        return vis_ok

    def _hand_state(self, t_ms: float, keypoints: np.ndarray) -> tuple[bool, bool, float]:
        """Returns (any_in_space, any_held_high, max_speed)."""
        hands: list[np.ndarray | None] = []
        held_high = False
        for part in (LEFT, RIGHT):
            pts = keypoints[part]
            if np.any(pts[:, :3]):
                centre = pts[:, :2].mean(0)
                in_space = float(centre[1]) < self.rest_y
                if float(centre[1]) < self.hold_y:
                    held_high = True
                hands.append(centre if in_space else None)
            else:
                hands.append(None)

        speed = 0.0
        if self._previous is not None:
            dt = max(t_ms - self._previous[0], 1.0) / 1000.0
            for now, before in zip(hands, self._previous[1], strict=True):
                if now is not None and before is not None:
                    speed = max(speed, float(np.linalg.norm(now - before)) / dt)
                elif now is not None and before is None:
                    # Hand entered signing space from rest/absent
                    speed = max(speed, self.start_speed * 1.15)
        self._previous = (t_ms, hands)
        return any(h is not None for h in hands), held_high, speed

    def update(self, t_ms: float, keypoints: np.ndarray) -> str | None:
        quality = self._quality_ok(keypoints)
        if not quality:
            present, held_high, speed = False, False, 0.0
        else:
            present, held_high, speed = self._hand_state(t_ms, keypoints)

        active = present and (speed >= (self.stop_speed if self.signing else self.start_speed))

        if not self.signing:
            if present and (active or self._streak > 0):
                self._streak += 1
            else:
                self._streak = 0
            if self._streak >= self.min_active_frames:
                self.signing = True
                self.truncated = False
                self._onset_ms = t_ms
                self._last_active_ms = t_ms
                self._rest_since_ms = None
                self._activity_history = [True]
                self._present_history = [present]
                self._transitions = [(t_ms, "idle->signing", "motion_hysteresis")]
                return "start"
            return None

        # Currently signing
        self._activity_history.append(active or held_high)
        self._present_history.append(present)

        # Static-hold preservation: elevated hand stays active even with low velocity
        if active or held_high:
            self._last_active_ms = t_ms
            self._rest_since_ms = None
        else:
            if self._rest_since_ms is None:
                self._rest_since_ms = t_ms

        dur = t_ms - self._onset_ms
        if dur >= self.max_duration_ms:
            self.truncated = True
            self._transitions.append((t_ms, "signing->ended", "max_duration_truncated"))
            self.signing = False
            self._streak = 0
            return "end_truncated"

        # Fast clean end when hands leave signing space / drop to rest for rest_end_ms
        if not present and self._rest_since_ms is not None and (t_ms - self._rest_since_ms) >= self.rest_end_ms:
            self._transitions.append((t_ms, "signing->ended", "hands_at_rest"))
            self.signing = False
            self._streak = 0
            return "end"

        # Slower end if hands stay low & still beyond pause_ms
        if (t_ms - self._last_active_ms) >= self.pause_ms:
            self._transitions.append((t_ms, "signing->ended", "pause"))
            self.signing = False
            self._streak = 0
            return "end"

        return None

    def trim_bounds(self, total_frames: int, preroll_count: int) -> tuple[int, int]:
        """Return (start_idx, end_idx_exclusive) trimming excess preroll and idle tail."""
        if total_frames <= 0:
            return 0, 0
        # Keep controlled preroll immediately before onset
        start = max(0, preroll_count - self.preroll_keep)
        # Trim trailing inactive frames beyond postroll_keep
        end = total_frames
        if self._activity_history:
            last_act = None
            for i in range(len(self._activity_history) - 1, -1, -1):
                if self._activity_history[i]:
                    last_act = i
                    break
            if last_act is not None:
                end = min(total_frames, preroll_count + last_act + 1 + self.postroll_keep)
        if end <= start:
            return 0, total_frames
        return start, end

    def reset(self) -> None:
        self.signing = False
        self.truncated = False
        self._streak = 0
        self._rest_since_ms = None
        self._activity_history.clear()
        self._present_history.clear()
        self._transitions.clear()
