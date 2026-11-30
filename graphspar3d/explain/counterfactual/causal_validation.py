"""Counterfactual causal validation orchestrator."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from graphspar3d.core.reproducibility import write_json
from graphspar3d.explain.counterfactual.edge_removal import run_edge_removal_tests
from graphspar3d.explain.counterfactual.metrics import aggregate_metrics
from graphspar3d.explain.counterfactual.node_removal import remove_node, run_node_removal_tests
from graphspar3d.explain.counterfactual.scene_mutation import diff_graphs, move_node, run_counterfactual_query
from graphspar3d.psg3d.graph.relation_recompute import recompute_spatial_edges

logger = logging.getLogger(__name__)


class CausalValidator:
    """Validate evidence causality via counterfactual interventions."""

    def __init__(self, scene_graph: dict):
        self.scene_graph = scene_graph

    def remove_node(self, node_id: str) -> dict:
        return remove_node(self.scene_graph, node_id)

    def move_node(self, node_id: str, relation: str, ref_id: str) -> dict:
        return move_node(self.scene_graph, node_id, relation, ref_id)

    def recompute_relations(self, graph: Optional[dict] = None) -> dict:
        return recompute_spatial_edges(graph or self.scene_graph)

    def diff_graphs(self, counterfactual: dict) -> dict:
        return diff_graphs(self.scene_graph, counterfactual)

    def answer_counterfactual(self, params: dict) -> str:
        from graphspar3d.core.scene_graph_io import build_node_index
        return run_counterfactual_query(self.scene_graph, params, build_node_index(self.scene_graph))

    def validate(
        self,
        question: str,
        original_answer: str,
        evidence: dict,
    ) -> dict:
        node_ids = evidence.get("node_ids", [])
        edge_triples = evidence.get("edge_triples", [])

        node_results = run_node_removal_tests(
            self.scene_graph, node_ids, question, original_answer
        )
        edge_results = run_edge_removal_tests(
            self.scene_graph, edge_triples, question, original_answer
        )
        metrics = aggregate_metrics(node_results, edge_results, original_answer)

        return {
            "question": question,
            "original_answer": original_answer,
            "node_removal_tests": node_results,
            "edge_removal_tests": edge_results,
            "metrics": metrics,
        }

    def run_and_save(
        self,
        question: str,
        original_answer: str,
        evidence: dict,
        output_dir: Path,
        report_path: Optional[Path] = None,
        plot_path: Optional[Path] = None,
    ) -> Path:
        report = self.validate(question, original_answer, evidence)
        out_path = report_path or Path(output_dir) / "counterfactual_report.json"
        write_json(report, out_path)
        n_tests = len(report.get("node_removal_tests", [])) + len(report.get("edge_removal_tests", []))
        if n_tests > 1:
            self._render_causal_importance(report, plot_path or Path(output_dir) / "causal_importance.png")
        else:
            logger.info("  Skipping counterfactual plot (%d test(s) — JSON only)", n_tests)
        return out_path

    def _render_causal_importance(self, report: dict, output_path: Path) -> None:
        """Single combined causal importance figure (nodes + edges)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        node_results = report.get("node_removal_tests", [])
        edge_results = report.get("edge_removal_tests", [])

        all_labels = (
            [f"N:{r.get('removed_label', r.get('removed_node', '?'))[:12]}" for r in node_results]
            + [f"E:{r['removed_edge']['relation']}" for r in edge_results if "removed_edge" in r]
        )
        all_scores = [r.get("causal_score", 0) for r in node_results + edge_results]

        fig, ax = plt.subplots(figsize=(8, max(3, len(all_labels) * 0.4 + 1)), dpi=200)
        if all_labels:
            ax.barh(all_labels, all_scores, color="#4466FF")
            ax.set_xlabel("Causal Score (necessity)")
            ax.set_title("Counterfactual Causal Importance")
            ax.set_xlim(0, 1.1)
        else:
            ax.text(0.5, 0.5, "No counterfactual tests", ha="center", va="center")
            ax.axis("off")
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Counterfactual plot → %s", output_path.name)
