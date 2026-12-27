"""Frame -> multi-cue features. Training and serving MUST use this module (schema-versioned)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

FEATURE_SCHEMA = "isl-mc-v1"
TARGET_FPS = 15
MAX_FRAMES = 192  # 12.8 s at TARGET_FPS
STREAMS = ("body", "left_hand", "right_hand", "face", "pose")

POSE_IDX = (0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 23, 24)
# brows, eyes, mouth: regions that can carry ISL non-manual grammar
FACE_IDX = (70, 63, 105, 66, 107, 300, 293, 334, 296, 336, 33, 133, 159, 145, 263, 362, 386, 374,
            61, 291, 13, 14, 0, 17)
NUM_POINTS = len(POSE_IDX) + 21 + 21 + len(FACE_IDX)
KP_DIM = NUM_POINTS * 4  # x, y, z, visibility

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 normalised to the frame


@dataclass(frozen=True)
class Landmarks:
    """Each array is (N, 4): x, y (normalised image coords), z, visibility. None = not detected."""
    pose: np.ndarray | None = None
    face: np.ndarray | None = None
    left_hand: np.ndarray | None = None
    right_hand: np.ndarray | None = None


@dataclass(frozen=True)
class FrameFeatures:
    body: np.ndarray        # (S, S, 3) uint8 RGB
    left_hand: np.ndarray   # (P, P, 3)
    right_hand: np.ndarray
    face: np.ndarray
    keypoints: np.ndarray   # (NUM_POINTS, 4) float32, shoulder-centred
    mask: np.ndarray        # (len(STREAMS),) bool


def landmark_box(points: np.ndarray | None, width: int, height: int, margin: float) -> Box | None:
    """Square (in pixels) box around points, returned in normalised coordinates."""
    if points is None or len(points) == 0:
        return None
    px = points[:, 0] * width
    py = points[:, 1] * height
    cx, cy = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
    side = max(px.max() - px.min(), py.max() - py.min(), 0.04 * height) * (1 + margin)
    half = side / 2
    if cx + half <= 0 or cy + half <= 0 or cx - half >= width or cy - half >= height:
        return None
    return (float((cx - half) / width), float((cy - half) / height),
            float((cx + half) / width), float((cy + half) / height))


def crop(frame: np.ndarray, box: Box | None, size: int) -> np.ndarray:
    """Crop with zero padding outside the frame, then resize. Missing box -> zeros."""
    if box is None:
        return np.zeros((size, size, 3), np.uint8)
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
    out = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1), 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def letterbox(frame: np.ndarray, size: int) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    small = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 3), np.uint8)
    y, x = (size - small.shape[0]) // 2, (size - small.shape[1]) // 2
    out[y:y + small.shape[0], x:x + small.shape[1]] = small
    return out


def normalise_keypoints(lm: Landmarks, width: int, height: int) -> np.ndarray:
    """Shoulder-centred, shoulder-width-scaled coordinates. Missing parts stay zero."""
    parts = [
        None if lm.pose is None else lm.pose[list(POSE_IDX)],
        lm.left_hand, lm.right_hand,
        None if lm.face is None else lm.face[list(FACE_IDX)],
    ]
    sizes = (len(POSE_IDX), 21, 21, len(FACE_IDX))
    aspect = np.array([width / height, 1.0], np.float32)
    centre = np.array([0.5 * width / height, 0.5], np.float32)
    scale = 0.3
    if lm.pose is not None:
        left, right = lm.pose[11, :2] * aspect, lm.pose[12, :2] * aspect
        span = float(np.linalg.norm(left - right))
        if span > 0.05:
            centre, scale = (left + right) / 2, span
    chunks = []
    for part, n in zip(parts, sizes, strict=True):
        out = np.zeros((n, 4), np.float32)
        if part is not None:
            out[:, :2] = (part[:, :2] * aspect - centre) / scale
            out[:, 2] = part[:, 2] / scale
            out[:, 3] = part[:, 3]
        chunks.append(out)
    return np.clip(np.concatenate(chunks), -8, 8)


def hand_boxes(lm: Landmarks, width: int, height: int) -> tuple[Box | None, Box | None, Box | None]:
    return (landmark_box(lm.left_hand, width, height, 0.5),
            landmark_box(lm.right_hand, width, height, 0.5),
            landmark_box(lm.face, width, height, 0.25))


def build_features(frame: np.ndarray, lm: Landmarks, body_size: int, part_size: int) -> FrameFeatures:
    h, w = frame.shape[:2]
    lbox, rbox, fbox = hand_boxes(lm, w, h)
    mask = np.array([True, lbox is not None, rbox is not None, fbox is not None, lm.pose is not None])
    return FrameFeatures(
        body=letterbox(frame, body_size), left_hand=crop(frame, lbox, part_size),
        right_hand=crop(frame, rbox, part_size), face=crop(frame, fbox, part_size),
        keypoints=normalise_keypoints(lm, w, h), mask=mask,
    )


def stack(frames: Sequence[FrameFeatures]) -> dict[str, np.ndarray]:
    if not frames:
        raise ValueError("no frames")
    return {name: np.stack([getattr(f, name) for f in frames])
            for name in ("body", "left_hand", "right_hand", "face", "keypoints", "mask")}


def resample_indices(timestamps_ms: Sequence[float], fps: int = TARGET_FPS, limit: int = MAX_FRAMES) -> list[int]:
    """Nearest-frame indices on a fixed-rate grid, so capture rate does not change model timing."""
    if not timestamps_ms:
        return []
    t = np.asarray(timestamps_ms, np.float64)
    grid = np.arange(t[0], t[-1] + 1e-6, 1000 / fps)
    right = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    left = np.clip(right - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[left] - grid) <= np.abs(t[right] - grid), left, right)
    if len(idx) > limit:
        idx = idx[np.linspace(0, len(idx) - 1, limit).round().astype(int)]
    return [int(i) for i in idx]
