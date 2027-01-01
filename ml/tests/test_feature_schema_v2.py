"""Tests for versioned isl-mc-v2 derived geometry features (no NaNs, visibility masking, shapes)."""
from __future__ import annotations

import numpy as np

from islml.features_v2 import FEATURE_SCHEMA_V2, derive_v2_keypoints


def test_v2_schema_name_and_output_shape_no_nans() -> None:
    assert FEATURE_SCHEMA_V2 == "isl-mc-v2"
    rng = np.random.default_rng(0)
    kp = rng.normal(0, 0.5, size=(24, 81, 4)).astype(np.float32)
    kp[:, :, 3] = 0.9
    mask = np.ones((24, 5), dtype=bool)
    out = derive_v2_keypoints(kp, mask)
    assert out.shape == (24, 993)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()


def test_v2_handles_all_zero_and_nans_safely() -> None:
    kp = np.zeros((10, 81, 4), dtype=np.float32)
    kp[3, 5, 0] = np.nan
    out = derive_v2_keypoints(kp, np.zeros((10, 5), dtype=bool))
    assert out.shape == (10, 993)
    assert np.isfinite(out).all()
    assert np.allclose(out, 0.0)


def test_v2_preserves_handedness_asymmetry() -> None:
    kp_left = np.zeros((8, 81, 4), dtype=np.float32)
    kp_right = np.zeros((8, 81, 4), dtype=np.float32)
    kp_left[:, 7:9, 3] = 0.9
    kp_right[:, 7:9, 3] = 0.9
    kp_left[:, 15:36, :2] = 0.3   # left hand active
    kp_left[:, 15:36, 3] = 0.9
    kp_right[:, 36:57, :2] = 0.3  # right hand active
    kp_right[:, 36:57, 3] = 0.9
    assert not np.allclose(derive_v2_keypoints(kp_left), derive_v2_keypoints(kp_right))
