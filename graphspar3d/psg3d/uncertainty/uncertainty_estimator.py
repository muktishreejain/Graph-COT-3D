"""Uncertainty estimation from Phase 1 signals (no training)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

from graphspar3d.core.reproducibility import write_json
from graphspar3d.psg3d.uncertainty.relation_confidence import annotate_edge, relation_uncertainty

logger = logging.getLogger(__name__)


class UncertaintyEstimator:
    """
    Propagate uncertainty from detection, segmentation, geometry, and relations.

    No Bayesian GNN — pure probabilistic arithmetic on existing signals.
    """

    def __init__(
        self,
        detections: Optional[dict] = None,
        masks: Optional[dict] = None,
        use_sam_score: bool = True,
    ):
        self.detections = detections or {}
        self.masks = masks or {}
        self.use_sam_score = use_sam_score
        self._det_conf = self._index_detections()
        self._sam_scores = self._index_sam_scores()
        self._mask_vis = self._index_masks()

    def _index_detections(self) -> Dict[str, float]:
        conf: Dict[str, float] = {}
        for det in self.detections.get("detections", []):
            conf[det["id"]] = float(det.get("confidence", 0.5))
        return conf

    def _index_sam_scores(self) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        for m in self.masks.get("masks", []):
            if "sam_score" in m:
                scores[m["id"]] = float(m["sam_score"])
        return scores

    def _index_masks(self) -> Dict[str, float]:
        vis: Dict[str, float] = {}
        for m in self.masks.get("masks", []):
            area = float(m.get("area", 0))
            bbox = m.get("bbox", [0, 0, 1, 1])
            bbox_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            vis[m["id"]] = min(1.0, area / bbox_area)
        return vis

    def estimate_node(self, node: dict) -> dict:
        nid = node["id"]
        if self.use_sam_score and nid in self._sam_scores:
            det_c = self._sam_scores[nid]
        else:
            det_c = self._det_conf.get(nid, 0.5)
        seg_c = self._mask_vis.get(nid, node.get("visibility", 0.5))
        geom_c = min(1.0, float(node.get("visibility", 0.5)))
        confidence = round(0.4 * det_c + 0.35 * seg_c + 0.25 * geom_c, 4)
        return {
            "id": nid,
            "label": node.get("label", nid),
            "confidence": confidence,
            "uncertainty": relation_uncertainty(confidence),
            "signals": {
                "detection": det_c,
                "segmentation": seg_c,
                "geometry": geom_c,
            },
        }

    def build_probabilistic_graph(self, scene_graph: dict) -> dict:
        nodes = [self.estimate_node(n) for n in scene_graph.get("nodes", [])]
        edges = []
        for e in scene_graph.get("edges", []):
            rel = annotate_edge(e)
            src_conf = next((n["confidence"] for n in nodes if n["id"] == e["source"]), 0.5)
            tgt_conf = next((n["confidence"] for n in nodes if n["id"] == e["target"]), 0.5)
            joint = round(rel["confidence"] * (src_conf + tgt_conf) / 2, 4)
            edges.append({
                "source": e["source"],
                "target": e["target"],
                **rel,
                "joint_confidence": joint,
                "joint_uncertainty": relation_uncertainty(joint),
            })
        return {
            "nodes": nodes,
            "edges": edges,
            "num_nodes": len(nodes),
            "num_edges": len(edges),
        }

    def run_and_save(
        self,
        scene_graph: dict,
        output_dir: Path,
    ) -> Path:
        payload = self.build_probabilistic_graph(scene_graph)
        return write_json(payload, Path(output_dir) / "probabilistic_graph.json")
