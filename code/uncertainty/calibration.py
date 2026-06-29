"""Calibration metrics for uncertainty estimates."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def expected_calibration_error(
    confidences: List[float],
    correct: List[bool],
    n_bins: int = 10,
) -> float:
    """ECE with equal-width bins."""
    if not confidences:
        return 0.0
    conf = np.array(confidences, dtype=float)
    corr = np.array(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.sum() == 0:
            continue
        avg_conf = conf[mask].mean()
        avg_acc = corr[mask].mean()
        ece += mask.sum() / len(conf) * abs(avg_conf - avg_acc)
    return round(float(ece), 4)


def brier_score(confidences: List[float], correct: List[bool]) -> float:
    if not confidences:
        return 0.0
    conf = np.array(confidences, dtype=float)
    corr = np.array(correct, dtype=float)
    return round(float(np.mean((conf - corr) ** 2)), 4)


def negative_log_likelihood(confidences: List[float], correct: List[bool]) -> float:
    if not confidences:
        return 0.0
    eps = 1e-7
    nll = 0.0
    for c, y in zip(confidences, correct):
        p = max(eps, min(1 - eps, c if y else 1 - c))
        nll -= np.log(p)
    return round(float(nll / len(confidences)), 4)


def auroc(confidences: List[float], correct: List[bool]) -> Optional[float]:
    """AUROC via rank statistic (no sklearn required)."""
    if not confidences or len(set(correct)) < 2:
        return None
    pairs = sorted(zip(confidences, correct), key=lambda x: x[0])
    n_pos = sum(correct)
    n_neg = len(correct) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    rank_sum = 0.0
    for i, (_, y) in enumerate(pairs):
        if y:
            rank_sum += i + 1
    u = rank_sum - n_pos * (n_pos + 1) / 2
    return round(float(u / (n_pos * n_neg)), 4)


def calibration_curve_data(
    confidences: List[float],
    correct: List[bool],
    n_bins: int = 10,
) -> Tuple[List[float], List[float]]:
    """Return (mean_confidence_per_bin, accuracy_per_bin)."""
    conf = np.array(confidences, dtype=float)
    corr = np.array(correct, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    mean_confs, accs = [], []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1])
        if mask.sum() == 0:
            continue
        mean_confs.append(float(conf[mask].mean()))
        accs.append(float(corr[mask].mean()))
    return mean_confs, accs
