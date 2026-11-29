"""
Hungarian (linear sum assignment) matching for CLEVR evaluation.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    xa1, ya1, xa2, ya2 = a[:4]
    xb1, yb1, xb2, yb2 = b[:4]
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
    return inter / union if union > 0 else 0.0


def _centroid_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return float(np.linalg.norm(np.array(a[:3]) - np.array(b[:3])))


def match_objects_hungarian(
    predictions: List[dict],
    ground_truth: List[dict],
    *,
    cost_mode: str = "iou",
    iou_threshold: float = 0.1,
) -> List[Tuple[int, int, float]]:
    """
    Match predicted objects to GT using Hungarian algorithm.

    Args:
        predictions: List with ``bbox`` and/or ``centroid``.
        ground_truth:  Same schema.

    Returns:
        List of (pred_idx, gt_idx, match_cost) tuples.
    """
    from scipy.optimize import linear_sum_assignment

    n_p, n_g = len(predictions), len(ground_truth)
    if n_p == 0 or n_g == 0:
        return []

    cost = np.zeros((n_p, n_g), dtype=np.float64)
    for i, pred in enumerate(predictions):
        for j, gt in enumerate(ground_truth):
            if cost_mode == "centroid" and "centroid" in pred and "centroid" in gt:
                cost[i, j] = _centroid_dist(pred["centroid"], gt["centroid"])
            else:
                iou = _bbox_iou(pred.get("bbox", [0, 0, 1, 1]), gt.get("bbox", [0, 0, 1, 1]))
                cost[i, j] = 1.0 - iou

    row_ind, col_ind = linear_sum_assignment(cost)
    pairs: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if cost_mode != "centroid" and (1.0 - cost[r, c]) < iou_threshold:
            continue
        pairs.append((int(r), int(c), float(cost[r, c])))
    return pairs


def match_by_id_map(
    predictions: List[dict],
    ground_truth: List[dict],
    pairs: List[Tuple[int, int, float]],
) -> Dict[str, dict]:
    """Map pred_id -> gt object dict for matched pairs."""
    mapping: Dict[str, dict] = {}
    for pi, gi, _ in pairs:
        pred_id = predictions[pi].get("id", f"pred_{pi}")
        mapping[pred_id] = ground_truth[gi]
    return mapping
