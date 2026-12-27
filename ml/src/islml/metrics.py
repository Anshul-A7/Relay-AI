"""Top-1, gloss error rate, corpus BLEU-4, temperature and abstention threshold."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence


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


def threshold_for_false_acceptance(confidences: list[float], correct: list[bool], target: float = 0.05) -> float:
    """Smallest threshold where (accepted and wrong) / all <= target. 1.0 means: accept nothing."""
    if not confidences:
        return 1.0
    for t in sorted({0.0, *confidences}):
        wrong = sum(c >= t and not ok for c, ok in zip(confidences, correct, strict=True))
        if wrong / len(confidences) <= target:
            return float(t)
    return 1.0
