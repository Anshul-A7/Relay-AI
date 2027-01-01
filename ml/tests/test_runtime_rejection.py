"""Tests for B2 selective risk, validation temperature fitting, and runtime no-detection rejection."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from islml.metrics import (
    classification_report_summary,
    fit_temperature,
    selective_risk_and_coverage,
    threshold_for_selective_risk,
)
from islml.runtime import Interpreter

ROOT = Path(__file__).resolve().parents[2]


def test_selective_risk_uses_accepted_denominator() -> None:
    # 4 samples: 3 accepted (1 wrong -> risk = 1/3 = 0.3333, NOT 1/4 = 0.25!)
    conf = np.array([0.9, 0.8, 0.7, 0.2])
    pred = np.array([0, 1, 2, 0])
    lbl = np.array([0, 0, 2, 1])
    rc = selective_risk_and_coverage(conf, pred, lbl, threshold=0.5)
    assert rc["n_accepted"] == 3
    assert rc["n_wrong_accepted"] == 1
    assert abs(rc["selective_risk"] - (1 / 3)) < 1e-6
    assert abs(rc["coverage"] - 0.75) < 1e-6


def test_selective_risk_handles_zero_accepted() -> None:
    rc = selective_risk_and_coverage([0.1, 0.2], [0, 1], [1, 0], threshold=0.95)
    assert rc["n_accepted"] == 0
    assert rc["selective_risk"] == 0.0
    assert rc["coverage"] == 0.0


def test_threshold_never_collapses_below_min_threshold() -> None:
    conf = [0.99, 0.98, 0.97]
    pred = [0, 1, 2]
    lbl = [0, 1, 2]
    thr = threshold_for_selective_risk(conf, pred, lbl, max_risk=0.05, min_threshold=0.25)
    assert thr >= 0.25


def test_fit_temperature_positive_finite_and_improves_nll() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(0, 6.0, size=(80, 5))
    labels = rng.integers(0, 5, size=80)
    # Overconfident miscalibrated logits should yield T > 1
    t = fit_temperature(logits, labels)
    assert math.isfinite(t) and 0.05 <= t <= 20.0
    raw_nll = classification_report_summary(logits, labels, [str(i) for i in range(5)], False)["nll"]
    cal_nll = classification_report_summary(logits / t, labels, [str(i) for i in range(5)], False)["nll"]
    assert cal_nll <= raw_nll + 1e-6


def test_demo_model_rejects_all_zero_input() -> None:
    interp = Interpreter(ROOT / "models/current", device="cpu")
    fake = {"keypoints": np.zeros((30, 81, 4), dtype=np.float32), "mask": np.zeros((30, 5), dtype=bool)}
    res = interp.interpret(fake)
    assert res.accepted is False
    assert res.kind == "none"
    assert res.text == ""
    assert res.rejection_reason == "empty_keypoints"


def test_demo_model_rejects_no_hands_and_truncation() -> None:
    interp = Interpreter(ROOT / "models/current", device="cpu")
    kp = np.ones((30, 81, 4), dtype=np.float32) * 0.1
    mask = np.zeros((30, 5), dtype=bool)
    mask[:, 4] = True  # pose present, NO hands
    res = interp.interpret({"keypoints": kp, "mask": mask})
    assert res.accepted is False
    assert res.rejection_reason == "no_hands_detected"
    # Hands present, truncated=True -> must reject with truncated_segment
    mask[:, 1] = True
    res2 = interp.interpret({"keypoints": kp, "mask": mask}, truncated=True)
    assert res2.accepted is False
    assert res2.rejection_reason == "truncated_segment"
