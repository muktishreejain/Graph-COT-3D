"""Uncertainty propagation and calibration statistics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


def propagate_node_uncertainty(node: dict) -> dict:
    """Aggregate per-attribute confidence into node uncertainty metadata."""
    conf = node.get("confidence", {})
    if isinstance(conf, (int, float)):
        conf = {"overall": float(conf)}
    shape_c = float(conf.get("shape", 0.5))
    color_c = float(conf.get("color", 0.5))
    size_c = float(conf.get("size", 0.5))
    material_c = float(conf.get("material", 0.5))
    existence_c = float(conf.get("existence", 0.5))

    abstentions: List[str] = []
    if shape_c < 0.45 or node.get("shape") == "unknown":
        abstentions.append("unknown_shape")
    if color_c < 0.40:
        abstentions.append("uncertain_color")
    if existence_c < 0.35:
        abstentions.append("uncertain_object")

    return {
        "shape_uncertainty": round(1.0 - shape_c, 4),
        "color_uncertainty": round(1.0 - color_c, 4),
        "size_uncertainty": round(1.0 - size_c, 4),
        "material_uncertainty": round(1.0 - material_c, 4),
        "existence_uncertainty": round(1.0 - existence_c, 4),
        "abstentions": abstentions,
    }


def compute_answer_confidence(
    nodes_used: Sequence[dict],
    edges_used: Sequence[dict],
) -> float:
    """Reasoning uncertainty from participating nodes and edges."""
    if not nodes_used:
        return 0.3
    node_conf = []
    for n in nodes_used:
        c = n.get("confidence", {})
        if isinstance(c, dict):
            node_conf.append(float(c.get("existence", 0.5)))
        else:
            node_conf.append(0.5)
    edge_conf = [float(e.get("relation_confidence", e.get("confidence", 0.5))) for e in edges_used]
    nc = sum(node_conf) / len(node_conf)
    ec = sum(edge_conf) / len(edge_conf) if edge_conf else nc
    return round(0.6 * nc + 0.4 * ec, 4)


def expected_calibration_error(
    confidences: Sequence[float],
    correct: Sequence[bool],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """ECE over confidence bins."""
    if not confidences:
        return {"ece": None, "bins": []}
    bins: List[dict] = []
    total = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences) if lo <= c < hi or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            continue
        acc = sum(1 for i in idx if correct[i]) / len(idx)
        mean_conf = sum(confidences[i] for i in idx) / len(idx)
        gap = abs(acc - mean_conf)
        ece += gap * len(idx) / total
        bins.append({
            "bin": b, "lo": lo, "hi": hi,
            "count": len(idx), "accuracy": round(acc, 4),
            "mean_confidence": round(mean_conf, 4), "gap": round(gap, 4),
        })
    return {"ece": round(ece, 4), "bins": bins, "n_samples": total}
