"""
Geometry helpers for 3D object lifting and confidence estimation.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def filter_depth_outliers(
    points: np.ndarray,
    low_pct: float = 5.0,
    high_pct: float = 95.0,
) -> np.ndarray:
    """
    Remove depth-axis outliers from masked 3D points (ray-smearing artifact).

    Keeps points whose z lies within [low_pct, high_pct] of the in-mask z distribution.
    """
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 10:
        return points

    z = points[:, 2]
    z_lo, z_hi = np.percentile(z, [low_pct, high_pct])
    keep = (z >= z_lo) & (z <= z_hi)
    filtered = points[keep]
    return filtered if len(filtered) >= 5 else points


def compute_geometry_stats(points: np.ndarray) -> dict:
    """Centroid, extent, and reliability from filtered 3D points."""
    if len(points) == 0:
        return {
            "centroid": [0.0, 0.0, 0.0],
            "extent": [0.0, 0.0, 0.0],
            "geometry_reliability": 0.0,
            "depth_std": 0.0,
        }

    centroid = points.mean(axis=0)
    extent = (points.max(axis=0) - points.min(axis=0)).tolist()
    z_std = float(np.std(points[:, 2]))
    # Lower depth variance → higher reliability (typical CLEVR object z_std < 0.05)
    geometry_reliability = float(np.clip(1.0 - z_std / 0.15, 0.0, 1.0))

    return {
        "centroid": centroid.tolist(),
        "extent": extent,
        "geometry_reliability": round(geometry_reliability, 4),
        "depth_std": round(z_std, 6),
    }


def infer_size_from_extent(
    extent: Sequence[float],
    scene_extents: Optional[Sequence[Sequence[float]]],
    *,
    small_ratio: float = 0.55,
) -> str:
    """Derive large/small from 3D bounding volume relative to scene."""
    if extent is None or len(extent) < 3:
        return "large"
    volume = abs(float(extent[0]) * float(extent[1]) * float(extent[2]))
    if volume <= 0:
        return "large"
    if not scene_extents:
        return "large"
    volumes = [
        abs(float(e[0]) * float(e[1]) * float(e[2]))
        for e in scene_extents
        if e and len(e) >= 3
    ]
    volumes = [v for v in volumes if v > 0]
    if not volumes:
        return "large"
    import statistics
    median_vol = statistics.median(volumes)
    return "small" if volume < small_ratio * median_vol else "large"


def existence_confidence(num_points: int, mask_area: int, sam_score: float) -> float:
    """Node existence confidence from mask support and SAM quality."""
    point_score = float(np.clip(num_points / 2000.0, 0.0, 1.0))
    area_score = float(np.clip(mask_area / 3000.0, 0.0, 1.0))
    sam = float(np.clip(sam_score, 0.0, 1.0))
    return round(0.4 * point_score + 0.3 * area_score + 0.3 * sam, 4)
