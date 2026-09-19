"""Size confidence from 3D extent clustering across scene objects."""

from __future__ import annotations

import statistics
from typing import List, Optional, Sequence


def _object_volume(extent: Sequence[float]) -> float:
    if not extent or len(extent) < 3:
        return 0.0
    return abs(float(extent[0]) * float(extent[1]) * float(extent[2]))


def two_cluster_threshold(volumes: List[float]) -> float:
    """Find the largest gap in sorted volumes to split small vs large."""
    positive = sorted(v for v in volumes if v > 0)
    if len(positive) < 2:
        return positive[0] if positive else 1.0

    best_gap = 0.0
    best_thresh = statistics.median(positive)
    for i in range(1, len(positive)):
        gap = positive[i] - positive[i - 1]
        if gap > best_gap:
            best_gap = gap
            best_thresh = (positive[i] + positive[i - 1]) / 2.0
    return best_thresh


def estimate_size_confidence(
    extent: Optional[Sequence[float]],
    scene_extents: Sequence[Sequence[float]],
    *,
    min_confidence: float = 0.35,
    max_confidence: float = 0.95,
) -> float:
    """
    Confidence that large/small assignment is correct, from 2-cluster volume split.

    Higher when the object's volume is far from the scene split threshold.
    """
    volume = _object_volume(extent or [])
    volumes = [_object_volume(e) for e in scene_extents]
    positive = [v for v in volumes if v > 0]
    if volume <= 0 or len(positive) < 2:
        return min_confidence

    thresh = two_cluster_threshold(positive)
    median_vol = statistics.median(positive)
    margin = abs(volume - thresh) / (median_vol + 1e-8)
    gap = max(positive) - min(positive)
    separation = gap / (median_vol + 1e-8)
    raw = min(1.0, margin * (0.5 + 0.5 * min(separation, 1.5)))
    return round(min_confidence + raw * (max_confidence - min_confidence), 4)
