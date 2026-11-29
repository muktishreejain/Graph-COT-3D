"""Size estimation from VGGT 3D extent (depth-normalized lateral metric)."""

from __future__ import annotations

import statistics
from typing import List, Optional, Sequence, Tuple

from graphspar3d.musep.perception.size_estimator import two_cluster_threshold


def lateral_metric_size(extent: Sequence[float]) -> float:
    """Max lateral 3D extent (x/y) in VGGT world units."""
    if not extent or len(extent) < 2:
        return 0.0
    return float(max(abs(float(extent[0])), abs(float(extent[1]))))


def _resolve_threshold(
    scene_lateral_metrics: Sequence[float],
    *,
    size_boundary: Optional[float],
    size_reference_median: Optional[float] = None,
    cluster_mode: str,
    scene_median_ratio: float = 0.75,
    min_cluster_gap: float = 0.35,
) -> Optional[float]:
    positive = sorted(m for m in scene_lateral_metrics if m > 0)
    scaled_boundary: Optional[float] = None
    if size_boundary is not None and positive:
        ref = size_reference_median or statistics.median(positive)
        if ref > 0:
            scaled_boundary = float(size_boundary) * (statistics.median(positive) / ref)

    if cluster_mode == "absolute":
        return scaled_boundary if scaled_boundary is not None else (
            float(size_boundary) if size_boundary is not None else None
        )

    tc: Optional[float] = None
    if len(positive) >= 2:
        tc = two_cluster_threshold(positive)
        if cluster_mode == "hybrid":
            gap = positive[-1] - positive[0]
            med = statistics.median(positive)
            rel_gap = gap / (med + 1e-8)
            if rel_gap < min_cluster_gap:
                tc = med * scene_median_ratio

    if cluster_mode == "hybrid" and tc is not None and scaled_boundary is not None:
        return (tc + scaled_boundary) / 2.0
    if tc is not None:
        return tc
    if scaled_boundary is not None:
        return scaled_boundary
    if size_boundary is not None:
        return float(size_boundary)
    return None


def _confidence(metric: float, threshold: float, *, min_confidence: float, max_confidence: float) -> float:
    margin = abs(metric - threshold) / (threshold + 1e-8)
    return round(min(max_confidence, min_confidence + min(1.0, margin) * 0.55), 4)


def estimate_size_from_3d_extent(
    extent: Sequence[float],
    scene_lateral_metrics: Sequence[float],
    *,
    size_boundary: Optional[float] = None,
    cluster_mode: str = "hybrid",
    min_confidence: float = 0.35,
    max_confidence: float = 0.95,
    size_reference_median: Optional[float] = None,
    scene_median_ratio: float = 0.75,
    min_cluster_gap: float = 0.35,
) -> Tuple[str, float]:
    """
    Assign small/large from VGGT point-map lateral extent.

    ``scene_two_cluster`` (default): per-scene split by largest gap in lateral metrics.
    ``absolute`` + ``size_boundary``: fixed threshold from config.
    """
    metric = lateral_metric_size(extent)
    threshold = _resolve_threshold(
        scene_lateral_metrics,
        size_boundary=size_boundary,
        size_reference_median=size_reference_median,
        cluster_mode=cluster_mode,
        scene_median_ratio=scene_median_ratio,
        min_cluster_gap=min_cluster_gap,
    )
    if threshold is None:
        return "large", min_confidence
    size = "small" if metric < threshold else "large"
    return size, _confidence(metric, threshold, min_confidence=min_confidence, max_confidence=max_confidence)


def assign_scene_sizes_3d(
    rows: List[dict],
    *,
    size_boundary: Optional[float] = None,
    cluster_mode: str = "scene_two_cluster",
) -> List[dict]:
    metrics = [r["lateral_metric"] for r in rows]
    threshold = _resolve_threshold(metrics, size_boundary=size_boundary, cluster_mode=cluster_mode)
    out = []
    for r in rows:
        m = r["lateral_metric"]
        if threshold is None:
            size, conf = "large", 0.35
        else:
            size = "small" if m < threshold else "large"
            conf = _confidence(m, threshold, min_confidence=0.35, max_confidence=0.95)
        out.append({**r, "size_prediction": size, "size_confidence": conf})
    return out


def compute_size_score(
    mask_area: int,
    extent: Sequence[float],
    *,
    mask_area_weight: float = 0.55,
    lateral_extent_weight: float = 0.45,
) -> Tuple[str, float, float]:
    """Legacy mask-area score (diagnostics only)."""
    lateral = lateral_metric_size(extent)
    area_norm = float(mask_area) / 10000.0
    raw = mask_area_weight * area_norm + lateral_extent_weight * lateral
    return "large", round(min(0.95, 0.35 + raw * 0.15), 4), round(raw, 6)
