# BUGFusion - statistical helpers (Wilcoxon + Vargha-Delaney A12)
# Harshdev Singh (3069793) - ISE coursework, April 2026

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon


def vargha_delaney_a12(a: Sequence[float], b: Sequence[float]) -> float:
    # A12 > 0.5 means a stochastically dominates b. Standard thresholds
    # (Vargha & Delaney, 2000): |A12-0.5| < 0.06 negligible, < 0.14 small,
    # < 0.21 medium, otherwise large.
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return float("nan")
    ranks = _rankdata(np.concatenate([a, b]))
    r1 = ranks[:m].sum()
    return float((r1 / m - (m + 1) / 2) / n)


def _rankdata(x: np.ndarray) -> np.ndarray:
    # Average-rank for ties (same convention scipy.stats.rankdata uses).
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(x) + 1)
    sx = x[order]
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and sx[j] == sx[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = ranks[order[i:j]].mean()
        i = j
    return ranks


def a12_magnitude(a12: float) -> str:
    d = abs(a12 - 0.5)
    if d < 0.06: return "negligible"
    if d < 0.14: return "small"
    if d < 0.21: return "medium"
    return "large"


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    # Two-sided paired Wilcoxon signed-rank. Falls back to (0,1) when the
    # two samples are identical (otherwise scipy raises).
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.allclose(a, b):
        return 0.0, 1.0
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)
