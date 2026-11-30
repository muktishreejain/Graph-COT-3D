"""
Confidence calibration metrics (ECE) and reliability diagrams.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import json
import numpy as np


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 10,
) -> Tuple[float, List[dict]]:
    """
    Compute Expected Calibration Error and per-bin stats.

    Returns:
        (ece, bins) where bins is list of dicts with bin_lower, bin_upper,
        avg_confidence, accuracy, count.
    """
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    if len(conf) == 0:
        return 0.0, []

    bins: List[dict] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        mask = (conf >= lo) & (conf < hi if b < n_bins - 1 else conf <= hi)
        if mask.sum() == 0:
            continue
        acc = float(corr[mask].mean())
        avg_conf = float(conf[mask].mean())
        weight = float(mask.sum()) / len(conf)
        ece += weight * abs(acc - avg_conf)
        bins.append({
            "bin_lower": round(lo, 2),
            "bin_upper": round(hi, 2),
            "avg_confidence": round(avg_conf, 4),
            "accuracy": round(acc, 4),
            "count": int(mask.sum()),
        })
    return round(float(ece), 4), bins


def save_reliability_diagram(
    confidences: Sequence[float],
    correct: Sequence[bool],
    output_path: Path,
    title: str = "Reliability Diagram",
    n_bins: int = 10,
) -> Path:
    """Save reliability diagram PNG."""
    import matplotlib.pyplot as plt

    ece, bins = expected_calibration_error(confidences, correct, n_bins=n_bins)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    if bins:
        xs = [b["avg_confidence"] for b in bins]
        ys = [b["accuracy"] for b in bins]
        ax.bar(xs, ys, width=0.08, alpha=0.7, label="Accuracy")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{title} (ECE={ece:.3f})")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_ece_report(
    name: str,
    confidences: Sequence[float],
    correct: Sequence[bool],
    output_dir: Path,
    n_bins: int = 10,
) -> dict:
    """Save ECE JSON + reliability PNG for one confidence channel."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ece, bins = expected_calibration_error(confidences, correct, n_bins=n_bins)
    report = {"name": name, "ece": ece, "n_samples": len(confidences), "bins": bins}
    json_path = output_dir / f"{name}_ece.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    if len(confidences) > 0:
        save_reliability_diagram(
            confidences, correct,
            output_dir / f"reliability_{name}.png",
            title=f"{name} confidence",
            n_bins=n_bins,
        )
    return report
