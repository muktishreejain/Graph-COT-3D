"""Aggregate uncertainty metrics."""

from __future__ import annotations

from typing import List, Optional

from graphspar3d.psg3d.uncertainty.calibration import (
    auroc,
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
)


def compute_uncertainty_metrics(
    confidences: List[float],
    correct: List[bool],
) -> dict:
    return {
        "ece": expected_calibration_error(confidences, correct),
        "brier_score": brier_score(confidences, correct),
        "nll": negative_log_likelihood(confidences, correct),
        "auroc": auroc(confidences, correct),
        "num_samples": len(confidences),
    }


def answer_confidence(prob_graph: dict, evidence: dict) -> float:
    """Aggregate confidence over evidence nodes and edges."""
    eids = set(evidence.get("node_ids", []))
    node_confs = [
        n["confidence"] for n in prob_graph.get("nodes", [])
        if n["id"] in eids
    ]
    if not node_confs:
        return 0.5
    return round(sum(node_confs) / len(node_confs), 4)
