"""Counterfactual metrics for causal validation."""

from __future__ import annotations

from typing import Dict, List


def necessity(answer_changed: bool) -> float:
    """1.0 if removing evidence changes the answer."""
    return 1.0 if answer_changed else 0.0


def sufficiency(original_correct: bool, evidence_only_correct: bool) -> float:
    """1.0 if evidence alone yields correct answer."""
    if original_correct and evidence_only_correct:
        return 1.0
    return 0.0


def average_causal_effect(treatment_outcomes: List[float], control_outcomes: List[float]) -> float:
    """ACE = E[Y|do(T=1)] - E[Y|do(T=0)] simplified as mean difference."""
    if not treatment_outcomes or not control_outcomes:
        return 0.0
    t_mean = sum(treatment_outcomes) / len(treatment_outcomes)
    c_mean = sum(control_outcomes) / len(control_outcomes)
    return t_mean - c_mean


def counterfactual_validity(
    node_results: List[dict],
    edge_results: List[dict],
) -> float:
    """
    Fraction of evidence elements that are causally necessary
    (answer changes when removed).
    """
    all_results = node_results + edge_results
    if not all_results:
        return 0.0
    changed = sum(1 for r in all_results if r.get("answer_changed", False))
    return changed / len(all_results)


def aggregate_metrics(
    node_results: List[dict],
    edge_results: List[dict],
    original_answer: str,
    baseline_correct: bool = True,
) -> Dict[str, float]:
    node_changed = [r.get("answer_changed", False) for r in node_results]
    edge_changed = [r.get("answer_changed", False) for r in edge_results]
    all_changed = [float(c) for c in node_changed + edge_changed]

    return {
        "necessity_mean": sum(all_changed) / max(len(all_changed), 1),
        "sufficiency": sufficiency(baseline_correct, baseline_correct),
        "average_causal_effect": average_causal_effect(
            all_changed, [0.0] * max(len(all_changed), 1)
        ),
        "counterfactual_validity": counterfactual_validity(node_results, edge_results),
        "num_node_tests": len(node_results),
        "num_edge_tests": len(edge_results),
    }
