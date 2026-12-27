"""Signing activity, phrase boundaries and framing hints. Motion heuristics, NOT a learned model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from islml.features import POSE_IDX, Landmarks

LEFT = slice(len(POSE_IDX), len(POSE_IDX) + 21)
RIGHT = slice(len(POSE_IDX) + 21, len(POSE_IDX) + 42)


@dataclass
class Segmenter:
    """Feed normalised keypoints (shoulder units). Returns 'start', 'end' or None."""
    start_frames: int = 3
    pause_ms: float = 900
    max_ms: float = 12_000
    on_speed: float = 0.45    # shoulder widths per second
    off_speed: float = 0.18
    rest_y: float = 1.7       # hands lower than this below the shoulders count as resting
    signing: bool = False
    _streak: int = 0
    _last_active: float = 0.0
    _began: float = 0.0
    _previous: tuple[float, list[np.ndarray | None]] | None = None

    def speed(self, t_ms: float, keypoints: np.ndarray) -> tuple[bool, float]:
        hands: list[np.ndarray | None] = []
        for part in (LEFT, RIGHT):
            pts = keypoints[part]
            centre = pts[:, :2].mean(0) if np.any(pts) else None
            hands.append(centre if centre is not None and centre[1] < self.rest_y else None)
        speed = 0.0
        if self._previous:
            dt = max(t_ms - self._previous[0], 1.0) / 1000
            for now, before in zip(hands, self._previous[1], strict=True):
                if now is not None and before is not None:
                    speed = max(speed, float(np.linalg.norm(now - before)) / dt)
                elif now is not None:
                    speed = max(speed, self.on_speed * 1.1)  # a hand just rose into signing space
        self._previous = (t_ms, hands)
        return any(h is not None for h in hands), speed

    def update(self, t_ms: float, keypoints: np.ndarray) -> str | None:
        present, speed = self.speed(t_ms, keypoints)
        active = present and speed > (self.off_speed if self.signing else self.on_speed)
        if active:
            self._last_active = t_ms
        if not self.signing:
            # a held sign after a raise still counts towards starting
            self._streak = self._streak + 1 if present and (active or self._streak) else 0
            if self._streak >= self.start_frames:
                self.signing, self._began, self._last_active = True, t_ms, t_ms
                return "start"
            return None
        if t_ms - self._last_active >= self.pause_ms or t_ms - self._began >= self.max_ms:
            self.reset()
            return "end"
        return None

    def reset(self) -> None:
        self.signing, self._streak = False, 0


def framing_hint(lm: Landmarks, brightness: float) -> str:
    if brightness < 45:
        return "too_dark"
    if lm.pose is None:
        return "no_person"
    left, right = lm.pose[11], lm.pose[12]
    if min(left[3], right[3]) < 0.5 or not all(0.02 < s[0] < 0.98 and s[1] < 0.95 for s in (left, right)):
        return "shoulders_hidden"
    span = abs(float(left[0] - right[0]))
    if span < 0.14:
        return "too_far"
    if span > 0.62:
        return "too_close"
    for hand in (lm.left_hand, lm.right_hand):
        if hand is not None and ((hand[:, :2] < 0.005) | (hand[:, :2] > 0.995)).any():
            return "hands_cut_off"
    return "ok"
