"""XAI fidelity metrics for evidence subgraphs."""

from __future__ import annotations

from typing import Dict, Set


def compute_fidelity(
    full_answer: str,
    subgraph_answer: str,
) -> float:
    """1.0 if evidence subgraph preserves the answer, else 0.0."""
    return 1.0 if str(full_answer).lower().strip() == str(subgraph_answer).lower().strip() else 0.0


def compute_sparsity(
    evidence_node_count: int,
    total_node_count: int,
) -> float:
    """Fraction of nodes removed (higher = sparser explanation)."""
    if total_node_count <= 0:
        return 0.0
    return 1.0 - (evidence_node_count / total_node_count)


def compute_sufficiency(
    full_answer: str,
    evidence_only_answer: str,
) -> float:
    """Evidence alone sufficient to produce same answer."""
    return compute_fidelity(full_answer, evidence_only_answer)


def compute_comprehensiveness(
    full_answer: str,
    complement_answer: str,
) -> float:
    """
    Comprehensiveness: answer changes when evidence is removed.
    1.0 if removing evidence changes answer (evidence is necessary).
    """
    return 0.0 if str(full_answer).lower() == str(complement_answer).lower() else 1.0


def compute_all_metrics(
    full_answer: str,
    evidence_answer: str,
    complement_answer: str,
    evidence_nodes: int,
    total_nodes: int,
) -> Dict[str, float]:
    return {
        "fidelity": compute_fidelity(full_answer, evidence_answer),
        "sparsity": compute_sparsity(evidence_nodes, total_nodes),
        "sufficiency": compute_sufficiency(full_answer, evidence_answer),
        "comprehensiveness": compute_comprehensiveness(full_answer, complement_answer),
    }
