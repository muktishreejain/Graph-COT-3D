"""Expected calibration error (ECE) and reliability metrics."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def expected_calibration_error(
    confidences: List[float],
    correct: List[bool],
    n_bins: int = 10,
) -> Tuple[float, float, dict]:
    """
    Compute ECE and MCE from per-prediction confidence and correctness.

    Returns (ece, mce, bin_details).
    """
    if not confidences:
        return 0.0, 0.0, {"bins": [], "n": 0}

    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(correct, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_rows = []
    n = len(conf)

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf < hi if i < n_bins - 1 else conf <= hi)
        if not mask.any():
            continue
        bin_conf = float(conf[mask].mean())
        bin_acc = float(acc[mask].mean())
        weight = float(mask.sum()) / n
        gap = abs(bin_acc - bin_conf)
        ece += weight * gap
        mce = max(mce, gap)
        bin_rows.append({
            "bin": i,
            "lo": round(float(lo), 3),
            "hi": round(float(hi), 3),
            "count": int(mask.sum()),
            "avg_confidence": round(bin_conf, 4),
            "avg_accuracy": round(bin_acc, 4),
            "gap": round(gap, 4),
        })

    return round(ece, 4), round(mce, 4), {"bins": bin_rows, "n": n}
