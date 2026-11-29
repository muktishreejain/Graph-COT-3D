"""Symbolic Executability / Graph Fidelity evaluation.

Executability asks: "can the symbolic program executor run over this
predicted scene graph at all?" A graph is non-executable if it is missing
nodes entirely, has no relations to traverse, or has invalid topology
(dangling edge references / self-loops). Each graph is assigned to exactly
one category so percentages sum to 100%.

Fidelity asks a stronger question: "does executing over this graph produce
correct reasoning outcomes?" When per-question reasoning traces with
ground-truth answers are available (``predictions.json`` produced by the
GraphSpaR-3D question-answering pipeline), fidelity is measured directly as
answer accuracy. Otherwise it is estimated from graph completeness
(node/edge coverage relative to ground truth) and relation correctness (the
consistency score).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

EXEC_SUCCESS = "success"
EXEC_MISSING_NODES = "missing_nodes"
EXEC_MISSING_EDGES = "missing_edges"
EXEC_INVALID_TOPOLOGY = "invalid_topology"


@dataclass
class ExecutabilityResult:
    image_id: str
    executable: bool
    reason: str  # one of EXEC_* constants


@dataclass
class FidelityResult:
    image_id: str
    fidelity: float
    method: str  # "measured" (from predictions.json) or "estimated"
    num_questions: int = 0
    num_correct: int = 0


def _has_dangling_or_selfloop_edges(graph: dict) -> bool:
    node_ids = {str(n.get("id")) for n in graph.get("nodes", [])}
    for e in graph.get("edges", []):
        src, tgt = str(e.get("source")), str(e.get("target"))
        if src == tgt:
            return True
        if src not in node_ids or tgt not in node_ids:
            return True
    return False


def compute_executability(image_id: str, pred_graph: dict) -> ExecutabilityResult:
    """Classify a predicted graph's executability by the symbolic executor."""
    nodes = pred_graph.get("nodes", [])
    edges = pred_graph.get("edges", [])

    if len(nodes) == 0:
        return ExecutabilityResult(image_id, False, EXEC_MISSING_NODES)
    if _has_dangling_or_selfloop_edges(pred_graph):
        return ExecutabilityResult(image_id, False, EXEC_INVALID_TOPOLOGY)
    if len(nodes) > 1 and len(edges) == 0:
        return ExecutabilityResult(image_id, False, EXEC_MISSING_EDGES)
    return ExecutabilityResult(image_id, True, EXEC_SUCCESS)


def _question_is_correct(p: dict) -> bool:
    """Whether a single predictions.json entry was answered correctly.

    Some pipeline runs store an explicit ``correct`` boolean; others (the
    per-image ``predictions.json`` written during graph generation) only
    store ``prediction`` and ``ground_truth`` and rely on the project's own
    CLEVR answer-matching rules (synonym/number/set normalization) to judge
    correctness, so we defer to that same logic here for consistency.
    """
    if "correct" in p and p["correct"] is not None:
        return bool(p["correct"])
    gt = p.get("ground_truth")
    if gt is None:
        return False
    from graphspar3d.benchmark.answer_matcher import answers_match

    return answers_match(str(p.get("prediction", "")), str(gt))


def compute_fidelity_measured(image_id: str, predictions_json: dict) -> FidelityResult:
    """Fidelity from real reasoning traces: fraction of questions answered correctly."""
    preds = predictions_json.get("predictions", [])
    if not preds:
        return FidelityResult(image_id, fidelity=float("nan"), method="measured", num_questions=0)
    correct = sum(1 for p in preds if _question_is_correct(p))
    return FidelityResult(
        image_id,
        fidelity=correct / len(preds),
        method="measured",
        num_questions=len(preds),
        num_correct=correct,
    )


def compute_fidelity_estimated(
    image_id: str,
    pred_graph: dict,
    gt_graph: dict,
    consistency_score: float,
) -> FidelityResult:
    """Estimate fidelity from graph completeness x relation correctness.

    Completeness = mean(node coverage, edge coverage) relative to GT,
    capped at 1.0. Relation correctness = the consistency score (fraction
    of non-contradictory relations), used as a proxy for whether the
    relations that exist are trustworthy enough to reason over.
    """
    gt_nodes = len(gt_graph.get("nodes", []))
    gt_edges = len(gt_graph.get("edges", []))
    pred_nodes = len(pred_graph.get("nodes", []))
    pred_edges = len(pred_graph.get("edges", []))

    node_coverage = 1.0 if gt_nodes == 0 else min(1.0, pred_nodes / gt_nodes)
    edge_coverage = 1.0 if gt_edges == 0 else min(1.0, pred_edges / gt_edges)
    completeness = (node_coverage + edge_coverage) / 2.0

    fidelity = completeness * consistency_score
    return FidelityResult(image_id, fidelity=fidelity, method="estimated")


def compute_fidelity(
    image_id: str,
    pred_graph: dict,
    gt_graph: dict,
    consistency_score: float,
    predictions_json: Optional[dict],
) -> FidelityResult:
    preds = predictions_json.get("predictions") if predictions_json is not None else None
    has_ground_truth = bool(preds) and any(p.get("ground_truth") is not None for p in preds)
    if has_ground_truth:
        return compute_fidelity_measured(image_id, predictions_json)
    return compute_fidelity_estimated(image_id, pred_graph, gt_graph, consistency_score)
