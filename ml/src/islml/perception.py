"""MediaPipe Holistic wrapper (general-purpose landmark extractor, not our sign model)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .features import Landmarks


def _array(points: Any) -> np.ndarray | None:
    if not points:
        return None
    if isinstance(points[0], list):  # some versions nest one list per person
        points = points[0]
    return np.array(
        [(p.x, p.y, p.z, 1.0 if p.visibility is None else p.visibility) for p in points], np.float32
    )


class HolisticPerception:
    """One instance per video stream: VIDEO mode keeps tracking state."""

    def __init__(self, model_path: Path) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(f"perception model missing: {model_path} (run START.bat)")
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_path.read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
        )
        self._landmarker = vision.HolisticLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> Landmarks:
        import mediapipe as mp

        self._last_ms = max(timestamp_ms, self._last_ms + 1)  # must be strictly increasing
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        r = self._landmarker.detect_for_video(image, self._last_ms)
        return Landmarks(
            pose=_array(r.pose_landmarks), face=_array(r.face_landmarks),
            left_hand=_array(r.left_hand_landmarks), right_hand=_array(r.right_hand_landmarks),
        )

    def close(self) -> None:
        self._landmarker.close()
