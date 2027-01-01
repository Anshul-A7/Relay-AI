"""Top-1, gloss error rate, corpus BLEU-4, temperature scaling, selective risk, and calibration."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np


def edit_distance(a: Sequence, b: Sequence) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def error_rate(refs: list[Sequence], hyps: list[Sequence]) -> float:
    total = sum(len(r) for r in refs)
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps, strict=True)) / max(total, 1)


def bleu(refs: list[str], hyps: list[str], max_n: int = 4) -> float:
    """Unsmoothed corpus BLEU on whitespace tokens, one reference, 0-100."""
    match = [0] * max_n
    total = [0] * max_n
    ref_len = hyp_len = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = ref.lower().split(), hyp.lower().split()
        ref_len += len(r)
        hyp_len += len(h)
        for n in range(1, max_n + 1):
            grams_r = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            grams_h = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            match[n - 1] += sum((grams_h & grams_r).values())
            total[n - 1] += sum(grams_h.values())
    if hyp_len == 0 or 0 in match:
        return 0.0
    precision = sum(math.log(m / t) for m, t in zip(match, total, strict=True)) / max_n
    return 100 * math.exp(min(0.0, 1 - ref_len / hyp_len) + precision)


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def nll_score(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    if len(labels) == 0:
        return 0.0
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        mask = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray, lo: float = 0.05, hi: float = 20.0) -> float:
    """Fit positive scalar temperature minimizing NLL on validation logits ONLY (golden-section search)."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    if len(labels) == 0:
        return 1.0

    def obj(log_t: float) -> float:
        t = math.exp(log_t)
        return nll_score(_softmax_rows(logits / t), labels)

    a, b = math.log(lo), math.log(hi)
    phi = (math.sqrt(5) - 1) / 2
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = obj(c), obj(d)
    for _ in range(48):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = obj(d)
    best_t = math.exp(0.5 * (a + b))
    if not math.isfinite(best_t) or best_t <= 0:
        return 1.0
    return float(max(lo, min(hi, best_t)))


def selective_risk_and_coverage(
    confidences: Sequence[float] | np.ndarray,
    predictions: Sequence[int] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Selective classification risk = wrong_accepted / n_accepted (NEVER wrong_accepted / total)."""
    conf = np.asarray(confidences, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.int64)
    lbl = np.asarray(labels, dtype=np.int64)
    n_total = len(lbl)
    if n_total == 0:
        return {"threshold": float(threshold), "n_total": 0, "n_accepted": 0, "n_wrong_accepted": 0,
                "selective_risk": 0.0, "coverage": 0.0}
    accepted = conf >= float(threshold)
    n_acc = int(accepted.sum())
    n_wrong = int((pred[accepted] != lbl[accepted]).sum()) if n_acc else 0
    return {
        "threshold": float(threshold),
        "n_total": n_total,
        "n_accepted": n_acc,
        "n_wrong_accepted": n_wrong,
        "selective_risk": float(n_wrong / n_acc) if n_acc else 0.0,
        "coverage": float(n_acc / n_total),
    }


def threshold_for_selective_risk(
    confidences: Sequence[float] | np.ndarray,
    predictions: Sequence[int] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    max_risk: float = 0.05,
    min_threshold: float = 0.25,
) -> float:
    """Smallest threshold >= min_threshold where selective_risk <= max_risk on validation. Returns 1.0 if none."""
    conf = np.asarray(confidences, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.int64)
    lbl = np.asarray(labels, dtype=np.int64)
    if len(lbl) == 0:
        return 1.0
    candidates = sorted({float(min_threshold), *(float(c) for c in conf if c >= min_threshold)})
    for t in candidates:
        rc = selective_risk_and_coverage(conf, pred, lbl, t)
        if rc["n_accepted"] > 0 and rc["selective_risk"] <= max_risk:
            return float(t)
    return 1.0


def threshold_for_false_acceptance(
    confidences: list[float],
    correct: list[bool],
    target: float = 0.05,
    min_threshold: float = 0.0,
) -> float:
    """Backward-compatible wrapper using selective risk denominator (wrong_accepted / n_accepted)."""
    if not confidences:
        return 1.0
    pred = np.ones(len(confidences), dtype=np.int64)
    lbl = np.asarray(correct, dtype=np.int64)
    return threshold_for_selective_risk(confidences, pred, lbl, max_risk=target, min_threshold=min_threshold)


def classification_report_summary(
    logits: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    include_per_class: bool = True,
) -> dict[str, Any]:
    probs = _softmax_rows(np.asarray(logits, dtype=np.float64))
    y = np.asarray(labels, dtype=np.int64)
    preds = probs.argmax(axis=1)
    n = len(y)
    top1 = float((preds == y).mean()) if n else 0.0
    k = min(5, probs.shape[1])
    topk = np.argsort(-probs, axis=1)[:, :k]
    top5 = float(np.mean([y[i] in topk[i] for i in range(n)])) if n else 0.0

    present_classes = sorted(set(y.tolist()))
    recalls: list[float] = []
    f1s: list[float] = []
    per_class: dict[str, dict[str, Any]] = {}
    for c in range(len(class_names)):
        tp = int(((preds == c) & (y == c)).sum())
        fp = int(((preds == c) & (y != c)).sum())
        fn = int(((preds != c) & (y == c)).sum())
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / sup if sup else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        if c in present_classes:
            recalls.append(rec)
            f1s.append(f1)
        if include_per_class:
            per_class[class_names[c]] = {
                "support": sup,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }

    out: dict[str, Any] = {
        "samples": n,
        "present_classes": len(present_classes),
        "total_classes": len(class_names),
        "top1": top1,
        "top5": top5,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "ece": expected_calibration_error(probs, y),
        "brier": brier_score(probs, y),
        "nll": nll_score(probs, y),
    }
    if include_per_class:
        out["per_class"] = per_class
    return out
