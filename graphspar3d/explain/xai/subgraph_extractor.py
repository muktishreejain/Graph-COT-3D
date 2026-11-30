"""Trace-guided evidence subgraph extraction (SubgraphX fallback)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from graphspar3d.core.reproducibility import write_json
from graphspar3d.explain.xai.evidence_graph import EvidenceGraph, build_evidence_graph

logger = logging.getLogger(__name__)

# SubgraphX is optional; custom trace-guided extraction is the default.
_SUBGRAPHX_AVAILABLE = False
try:
    import importlib
    importlib.util.find_spec("subgraphx")
    _SUBGRAPHX_AVAILABLE = True
except ImportError:
    pass


class SubgraphExtractor:
    """
    Extract evidence subgraph from reasoning trace + scene graph.

    Primary: trace-guided (graph-grounded, no training).
    Fallback label: SubgraphX interface stub for future integration.
    """

    def __init__(self, method: str = "trace_guided"):
        self.method = method
        if method == "subgraphx" and not _SUBGRAPHX_AVAILABLE:
            logger.warning("SubgraphX not installed — falling back to trace_guided.")
            self.method = "trace_guided"

    def extract(self, scene_graph: dict, trace_dict: dict) -> EvidenceGraph:
        if self.method == "subgraphx" and _SUBGRAPHX_AVAILABLE:
            return self._extract_subgraphx(scene_graph, trace_dict)
        return build_evidence_graph(scene_graph, trace_dict)

    def _extract_subgraphx(self, scene_graph: dict, trace_dict: dict) -> EvidenceGraph:
        # Placeholder for SubgraphX integration — falls back to trace-guided.
        logger.info("SubgraphX integration not yet wired; using trace_guided.")
        return build_evidence_graph(scene_graph, trace_dict)

    def run_and_save(
        self,
        scene_graph: dict,
        trace_dict: dict,
        output_dir: Path,
    ) -> Path:
        evidence = self.extract(scene_graph, trace_dict)
        payload = {
            **evidence.to_dict(),
            "method": self.method,
            "question": trace_dict.get("question", ""),
        }
        return write_json(payload, Path(output_dir) / "evidence_subgraph.json")
