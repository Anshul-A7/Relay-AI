"""Unit tests for SegmenterV2: static holds, fast signs, hands absent, raised hand, idle, truncation."""
from __future__ import annotations

import numpy as np

from islml.features import POSE_IDX
from islserver.segmenter_v2 import SegmenterV2

LEFT = slice(len(POSE_IDX), len(POSE_IDX) + 21)
RIGHT = slice(len(POSE_IDX) + 21, len(POSE_IDX) + 42)


def _kp(left_xy=None, right_xy=None, pose_vis=0.95) -> np.ndarray:
    arr = np.zeros((81, 4), dtype=np.float32)
    # Valid shoulders (indices 7, 8 in POSE_IDX)
    arr[7] = [-0.5, 0.0, 0.0, pose_vis]
    arr[8] = [0.5, 0.0, 0.0, pose_vis]
    if left_xy is not None:
        arr[LEFT, :2] = np.array(left_xy, dtype=np.float32)
        arr[LEFT, 3] = 0.9
    if right_xy is not None:
        arr[RIGHT, :2] = np.array(right_xy, dtype=np.float32)
        arr[RIGHT, 3] = 0.9
    return arr


def test_no_hands_and_low_visibility_never_start() -> None:
    seg = SegmenterV2()
    for i in range(40):
        assert seg.update(i * 66.7, _kp()) is None
    for i in range(40, 80):
        assert seg.update(i * 66.7, _kp(left_xy=[0.2, 0.5], pose_vis=0.05)) is None
    assert not seg.signing


def test_static_held_sign_is_preserved_not_cut_at_600ms() -> None:
    seg = SegmenterV2()
    events = []
    # Hand rises rapidly into signing space -> starts
    events.append(seg.update(0, _kp(right_xy=[0.3, 1.4])))
    events.append(seg.update(67, _kp(right_xy=[0.3, 0.9])))
    events.append(seg.update(133, _kp(right_xy=[0.3, 0.5])))
    assert "start" in events
    # Hold completely STILL for 1500 ms (well past V1's 600ms cut!)
    for i in range(3, 26):
        assert seg.update(i * 66.7, _kp(right_xy=[0.3, 0.5])) is None
    assert seg.signing
    # Now drop hands out of view -> ends cleanly after rest_end_ms (1000 ms)
    end_ev = None
    for i in range(26, 50):
        ev = seg.update(i * 66.7, _kp())
        if ev is not None:
            end_ev = ev
            break
    assert end_ev == "end"
    assert not seg.truncated


def test_max_duration_sets_truncated_flag() -> None:
    seg = SegmenterV2(max_duration_ms=1000.0)
    ev = None
    for i in range(40):
        x = 0.2 + 0.3 * np.sin(i * 0.5)
        e = seg.update(i * 66.7, _kp(right_xy=[x, 0.6]))
        if e == "end_truncated":
            ev = e
            break
    assert ev == "end_truncated"
    assert seg.truncated


def test_trim_bounds_caps_preroll_and_tail() -> None:
    seg = SegmenterV2(preroll_keep=3, postroll_keep=2)
    seg._activity_history = [True] * 10 + [False] * 8
    start, end = seg.trim_bounds(total_frames=24, preroll_count=6)
    assert start == 3  # 6 - 3 preroll kept
    assert end == 18   # 6 + 9 + 1 + 2 postroll kept


def test_idle_hands_below_rest_y_do_not_trigger() -> None:
    seg = SegmenterV2()
    for i in range(30):
        y = 1.9 + 0.05 * np.sin(i)
        assert seg.update(i * 66.7, _kp(left_xy=[-0.4, y], right_xy=[0.4, y])) is None
    assert not seg.signing


def test_fast_single_hand_sign_starts_and_ends() -> None:
    seg = SegmenterV2(rest_end_ms=300.0)
    evs = [seg.update(i * 66.7, _kp(left_xy=[-0.2, 0.5 + 0.3 * np.sin(i)])) for i in range(8)]
    assert "start" in evs
    end_evs = [seg.update((8 + i) * 66.7, _kp()) for i in range(10)]
    assert "end" in end_evs
