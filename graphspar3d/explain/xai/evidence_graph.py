"""Evidence subgraph data structure."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class EvidenceGraph:
    """Minimal evidence subgraph extracted from reasoning trace."""
    nodes: List[str] = field(default_factory=list)       # node labels
    node_ids: List[str] = field(default_factory=list)    # node ids
    edges: List[str] = field(default_factory=list)       # relation names
    edge_triples: List[List[str]] = field(default_factory=list)  # [src, tgt, rel]
    anchor_label: str = ""
    relation: str = ""

    def to_dict(self) -> dict:
        return {
            "nodes": self.nodes,
            "node_ids": self.node_ids,
            "edges": self.edges,
            "edge_triples": self.edge_triples,
            "num_nodes": len(self.node_ids),
            "num_edges": len(self.edge_triples),
            "anchor_label": self.anchor_label,
            "relation": self.relation,
        }


def _evidence_node_ids(steps: List[dict]) -> tuple[List[str], str, str]:
    """Select evidence nodes: related set for relational queries, filtered set for count."""
    if not steps:
        return [], "", ""

    anchor_label = ""
    relation = ""

    fallback_ids: List[str] = []
    for step in reversed(steps):
        meta = step.get("metadata", {})
        returned = meta.get("returned_nodes")
        if not returned:
            continue
        step_anchor = str(meta.get("query_object") or meta.get("anchor_label") or "")
        step_rel = str(meta.get("query_relation") or meta.get("relation") or "")
        if step_rel:
            anchor_label = step_anchor
            relation = step_rel
            logger.info(
                "Evidence from relational step: %d node(s), anchor=%r relation=%r",
                len(returned),
                anchor_label or meta.get("anchor_ids"),
                relation,
            )
            return list(returned), anchor_label, relation
        if not fallback_ids:
            fallback_ids = list(returned)
            anchor_label = step_anchor
            relation = step_rel

    last = steps[-1]
    if last.get("operation") in ("count", "exist"):
        ids = last.get("output_nodes") or last.get("input_nodes") or []
        logger.info("Evidence from terminal %s step: %d node(s)", last.get("operation"), len(ids))
        return list(ids), "", ""

    node_ids: List[str] = []
    for step in steps:
        if step.get("operation") in ("filter",):
            continue
        for nid in step.get("output_nodes", []):
            if nid not in node_ids:
                node_ids.append(nid)
    if node_ids:
        logger.info("Evidence from non-filter trace outputs: %d node(s)", len(node_ids))
        return node_ids, anchor_label, relation

    for step in steps:
        for nid in step.get("input_nodes", []) + step.get("output_nodes", []):
            if nid not in node_ids:
                node_ids.append(nid)
    logger.info("Evidence from full trace union: %d node(s)", len(node_ids))
    return node_ids, anchor_label, relation


def build_evidence_graph(
    scene_graph: dict,
    trace_dict: dict,
) -> EvidenceGraph:
    """Build evidence graph from reasoning trace (used by subgraph_extractor)."""
    from graphspar3d.core.scene_graph_io import build_node_index, node_label

    node_index = build_node_index(scene_graph)
    steps = trace_dict.get("steps", [])

    node_ids, anchor_label, relation = _evidence_node_ids(steps)

    edge_triples: List[List[str]] = []
    edge_names: List[str] = []
    for step in steps:
        for triple in step.get("metadata", {}).get("edges", []) or step.get("metadata", {}).get("matched_edges", []):
            if len(triple) >= 3:
                key = triple[:3]
                if key not in edge_triples:
                    edge_triples.append(key)
                    edge_names.append(triple[2])
        for triple in step.get("metadata", {}).get("matched_edges", []):
            if len(triple) >= 3:
                key = triple[:3]
                if key not in edge_triples:
                    edge_triples.append(key)
                    edge_names.append(triple[2])

    labels = [node_label(node_index[nid]) for nid in node_ids if nid in node_index]
    logger.info("Evidence labels (%d): %s", len(labels), labels)
    return EvidenceGraph(
        nodes=labels,
        node_ids=node_ids,
        edges=sorted(set(edge_names)),
        edge_triples=edge_triples,
        anchor_label=anchor_label,
        relation=relation,
    )
