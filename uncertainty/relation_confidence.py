"""Relation confidence from spatial edge features."""

from __future__ import annotations

import math
from typing import Dict


def relation_confidence_from_features(features: dict) -> float:
    """
    Compute relation confidence from edge features (no training).

    Uses depth difference magnitude, overlap ratio, and distance consistency.
    """
    depth_diff = abs(float(features.get("depth_difference", 0.0)))
    overlap = float(features.get("overlap_ratio", 0.0))
    distance = float(features.get("distance", 0.0))
    occlusion = float(features.get("occlusion_score", 0.0))

    depth_conf = 1.0 - math.exp(-depth_diff / 0.05)
    overlap_conf = min(1.0, overlap * 2.0)
    dist_conf = 1.0 - math.exp(-distance / 0.2)
    occ_conf = min(1.0, occlusion * 3.0)

    return round(min(1.0, 0.4 * depth_conf + 0.25 * overlap_conf + 0.2 * dist_conf + 0.15 * occ_conf), 4)


def relation_uncertainty(confidence: float) -> float:
    return round(max(0.0, 1.0 - confidence), 4)


def annotate_edge(edge: dict) -> Dict[str, float]:
    conf = relation_confidence_from_features(edge.get("features", {}))
    return {
        "relation": edge.get("relation", "unknown"),
        "confidence": conf,
        "uncertainty": relation_uncertainty(conf),
    }
