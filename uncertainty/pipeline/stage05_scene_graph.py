"""
Stage 05 — Probabilistic 3D Scene Graph (geometry-only, no CLIP).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional

import networkx as nx
import numpy as np
from PIL import Image

from graph.scene_graph_builder import SceneGraphBuilder, SceneGraphRelationConfig
from utils.occlusion_edges import add_nearest_behind_occlusion_edges
from utils.spatial_relations import OcclusionEdgeConfig, occlusion_pair_score

logger = logging.getLogger(__name__)


def _add_occlusion_edges(
    G: nx.MultiDiGraph,
    object_masks: Dict[str, np.ndarray],
    occ_cfg: OcclusionEdgeConfig,
) -> int:
    """
    Emit occlusion edges using mask overlap + depth (CLEVR: smaller z = nearer occluder).

    occluded_by: (farther, nearer). occludes: inverse for relate_occludes traversal.
    """
    ids = list(G.nodes)
    added = 0
    for i, id_a in enumerate(ids):
        for id_b in ids[i + 1 :]:
            mask_a = object_masks.get(id_a)
            mask_b = object_masks.get(id_b)
            if mask_a is None or mask_b is None:
                continue
            node_a = G.nodes[id_a]
            node_b = G.nodes[id_b]
            az = float(node_a["centroid"][2])
            bz = float(node_b["centroid"][2])
            pair_conf = min(
                float(node_a.get("confidence", {}).get("existence", 0.5)
                      if isinstance(node_a.get("confidence"), dict) else 0.5),
                float(node_b.get("confidence", {}).get("existence", 0.5)
                      if isinstance(node_b.get("confidence"), dict) else 0.5),
            )

            if bz < az:
                ok, occ_score = occlusion_pair_score(mask_a, mask_b, az, bz, occ_cfg)
                if ok:
                    conf = round(float(np.clip(occ_score * pair_conf, 0.05, 1.0)), 4)
                    G.add_edge(
                        id_a, id_b, relation="occluded_by", confidence=conf,
                        relation_confidence=conf, occlusion_score=occ_score,
                    )
                    G.add_edge(
                        id_b, id_a, relation="occludes", confidence=conf,
                        relation_confidence=conf, occlusion_score=occ_score,
                    )
                    added += 2
            elif az < bz:
                ok, occ_score = occlusion_pair_score(mask_b, mask_a, bz, az, occ_cfg)
                if ok:
                    conf = round(float(np.clip(occ_score * pair_conf, 0.05, 1.0)), 4)
                    G.add_edge(
                        id_b, id_a, relation="occluded_by", confidence=conf,
                        relation_confidence=conf, occlusion_score=occ_score,
                    )
                    G.add_edge(
                        id_a, id_b, relation="occludes", confidence=conf,
                        relation_confidence=conf, occlusion_score=occ_score,
                    )
                    added += 2

    logger.info(
        "[Stage 5] Occlusion edges added: %d (min_overlap=%.3f dilate=%d)",
        added, occ_cfg.min_mask_overlap, occ_cfg.mask_dilate_px,
    )
    return added


class Stage05SceneGraph:
    """Build spatial scene graph from lifted 3D objects and attributes.

    `backend="heuristic"` (default) is the original, unmodified threshold-based
    `SceneGraphBuilder` path — zero behavior change unless `backend="ordspar"`
    is explicitly requested. `backend="ordspar"` swaps in the trainable
    `OrdSpaRSceneGraphModel` (see `ordspar/`) for graph *construction* only;
    `SceneGraphBuilder` is still used for its generic `to_dict()`/`save_png()`/
    `save_json()` serialization helpers regardless of backend, since OrdSpaR's
    `SymbolicDecoder` already produces the same schema those helpers assume.
    """

    def __init__(
        self,
        depth_threshold: float = 0.05,
        lateral_threshold: float = 0.05,
        overlap_iou_threshold: float = 0.15,
        occlusion_iou_threshold: float = 0.10,
        occlusion_depth_threshold: float = 0.05,
        graph_layout: str = "spring",
        figure_dpi: int = 300,
        figure_size: tuple = (14, 10),
        backend: str = "heuristic",
        ordspar_checkpoint: Optional[str] = None,
        ordspar_device: str = "cuda",
        **relation_kwargs,
    ):
        if backend not in ("heuristic", "ordspar"):
            raise ValueError(f"backend must be 'heuristic' or 'ordspar', got {backend!r}")
        self.backend = backend
        self.ordspar_checkpoint = ordspar_checkpoint
        self.ordspar_device = ordspar_device
        self._ordspar_model = None
        self._ordspar_decoder = None
        self._dinov2_encoder = None
        # Populated by _run_inference_ordspar(); lets a caller build an
        # OrdSpaRRecomputeContext (graph/relation_recompute.py) for
        # counterfactual re-inference without re-running SAM2/VGGT/DINOv2.
        self._ordspar_last_bundles: Optional[Dict[str, object]] = None
        self._ordspar_last_image_size: Optional[tuple] = None

        reserved = {"graph_layout", "figure_dpi", "figure_size", "overlap_iou_threshold"}
        self._builder = SceneGraphBuilder(
            depth_threshold=depth_threshold,
            lateral_threshold=lateral_threshold,
            overlap_iou_threshold=overlap_iou_threshold,
            occlusion_iou_threshold=occlusion_iou_threshold,
            occlusion_depth_threshold=occlusion_depth_threshold,
            store_clip_embedding=False,
            graph_layout=graph_layout,
            figure_dpi=figure_dpi,
            figure_size=figure_size,
            **{k: v for k, v in relation_kwargs.items() if k not in reserved},
        )

    def load_model(self) -> None:
        if self.backend != "ordspar":
            return
        from ordspar.model import OrdSpaRSceneGraphModel
        from ordspar.symbolic_decoder import SymbolicDecoder
        from models.dinov2_encoder import Dinov2Encoder
        from utils.checkpoint_paths import resolve_dinov2_dir

        if self.ordspar_checkpoint:
            self._ordspar_model = OrdSpaRSceneGraphModel.load_checkpoint(
                self.ordspar_checkpoint, map_location=self.ordspar_device,
            )
        else:
            logger.warning(
                "[Stage 5] backend='ordspar' but no ordspar_checkpoint given — "
                "using randomly-initialized weights (train_ordspar.py first for real results)."
            )
            self._ordspar_model = OrdSpaRSceneGraphModel()
        self._ordspar_model = self._ordspar_model.to(self.ordspar_device).eval()
        self._ordspar_decoder = SymbolicDecoder()

        self._dinov2_encoder = Dinov2Encoder(resolve_dinov2_dir(), device=self.ordspar_device)
        self._dinov2_encoder.load_model()

    def unload_model(self) -> None:
        if self._dinov2_encoder is not None:
            self._dinov2_encoder.unload_model()
            self._dinov2_encoder = None
        self._ordspar_model = None
        self._ordspar_decoder = None

    def run_inference(
        self,
        objects_3d: Dict[str, dict],
        masks_dir: Path,
        object_attributes: Optional[Dict[str, dict]] = None,
        image_path: str = "",
    ):
        masks_dir = Path(masks_dir)
        masks_json_path = masks_dir / "masks.json"
        masks_data: list = []
        image_size = (480, 320)
        if masks_json_path.exists():
            with open(masks_json_path) as f:
                mj = json.load(f)
            masks_data = mj.get("masks", [])
            image_size = tuple(mj.get("image_size", [480, 320]))
        mask_meta_by_id = {m["id"]: m for m in masks_data}

        if self.backend == "ordspar":
            return self._run_inference_ordspar(objects_3d, masks_dir, mask_meta_by_id, image_size, image_path)

        from utils.spatial_relations import load_masks_for_objects
        object_masks = load_masks_for_objects(masks_data, masks_dir, image_size)

        object_crops: Dict[str, np.ndarray] = {}
        for obj_id in objects_3d:
            crop_path = masks_dir / "masks" / "crops" / f"{obj_id}_crop.png"
            if crop_path.exists():
                object_crops[obj_id] = np.array(Image.open(crop_path).convert("RGB"))

        G = self._builder.build(
            objects_3d=objects_3d,
            clip_embeddings=None,
            object_crops=object_crops,
            object_attributes=object_attributes,
            object_masks=object_masks,
            mask_meta_by_id=mask_meta_by_id,
        )
        from pipeline_io.config import load_merged_config
        merged_cfg = load_merged_config()
        occ_cfg = OcclusionEdgeConfig.from_merged_config(merged_cfg)
        occ_mode = str(merged_cfg.get("occlusion", {}).get("mode", "nearest_behind")).lower()
        occ_added = 0
        if occ_mode in ("nearest_behind", "both"):
            occ_added += add_nearest_behind_occlusion_edges(G)
        if occ_mode in ("mask_overlap", "both"):
            occ_added += _add_occlusion_edges(G, object_masks, occ_cfg)
        logger.info("[Stage 5] Occlusion edges added: %d (mode=%s)", occ_added, occ_mode)
        logger.info("[Stage 5] Scene graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
        return G

    def _run_inference_ordspar(
        self,
        objects_3d: Dict[str, dict],
        masks_dir: Path,
        mask_meta_by_id: Dict[str, dict],
        image_size,
        image_path: str,
    ):
        """OrdSpaR backend: NodeEncoder -> EdgeEncoder -> RelationAwareGraphTransformer
        -> PredictionHeads -> SymbolicDecoder, then converted to the same
        nx.MultiDiGraph shape `SceneGraphBuilder.build()` produces so every
        downstream step in `run()` (visibility scoring, consistency
        validation, uncertainty propagation, save_outputs) works unmodified."""
        if self._ordspar_model is None or self._ordspar_decoder is None:
            raise RuntimeError("Stage05SceneGraph(backend='ordspar') requires load_model() before run_inference().")

        from ordspar.pipeline_adapter import build_object_feature_bundles, dict_to_networkx

        bundles = build_object_feature_bundles(objects_3d, masks_dir, self._dinov2_encoder, mask_meta_by_id)
        image_width, image_height = image_size
        self._ordspar_last_bundles = {b.object_id: b for b in bundles}
        self._ordspar_last_image_size = (float(image_width), float(image_height))

        import torch
        with torch.no_grad():
            graph_dict = self._ordspar_model.infer_scene_graph(
                bundles, float(image_width), float(image_height), self._ordspar_decoder, image_path=image_path,
            )
        G = dict_to_networkx(graph_dict)
        logger.info("[Stage 5] (ordspar) Scene graph: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())
        return G

    def save_outputs(self, G, output_dir: Path, image_path: str, *, skip_png: bool = False) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        scene_png = output_dir / "scene_graph.png"
        if not skip_png:
            self._builder.save_png(G, output_dir, out_path=scene_png)
        graph_dict = self._builder.to_dict(
            G, image_path=image_path, graph_image=str(scene_png) if not skip_png else "",
        )
        from graph.node_identity import apply_node_harmonization
        graph_dict = apply_node_harmonization(graph_dict)
        return self._builder.save_json(graph_dict, output_dir)

    def run(
        self,
        objects_3d_json_path: Path,
        masks_dir: Path,
        output_dir: Path,
        image_path: Path,
        attributes_json_path: Optional[Path] = None,
        skip_visualization: bool = False,
    ):
        with open(objects_3d_json_path) as f:
            objects_3d = json.load(f)["objects"]

        object_attributes: Dict[str, dict] = {}
        if attributes_json_path and Path(attributes_json_path).exists():
            from uncertainty.pipeline.stage02_attributes import Stage02Attributes
            object_attributes = Stage02Attributes.attributes_by_id(
                Stage02Attributes.load_from_json(attributes_json_path)
            )

        G = self.run_inference(objects_3d, masks_dir, object_attributes, image_path=str(image_path))
        graph_dict_pre = self._builder.to_dict(G, image_path=str(image_path))

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if self.backend == "ordspar":
            # Visibility/occlusion already come from OrdSpaR's VisibilityHead/
            # OcclusionHead (Stage 5/6) — the mask-based heuristic below would
            # silently overwrite the learned values, so it's skipped here.
            occ_report = {
                "note": "backend='ordspar': visibility from VisibilityHead, occlusion from OcclusionHead",
                "num_objects": G.number_of_nodes(),
            }
        else:
            from utils.spatial_relations import load_masks_for_objects
            masks_json_path = Path(masks_dir) / "masks.json"
            masks_data, image_size = [], (480, 320)
            if masks_json_path.exists():
                with open(masks_json_path) as f:
                    mj = json.load(f)
                masks_data = mj.get("masks", [])
                image_size = tuple(mj.get("image_size", [480, 320]))
            object_masks = load_masks_for_objects(masks_data, Path(masks_dir), image_size)

            from perception.visibility import compute_visibility_scores
            vis_cfg = {}
            try:
                from pipeline_io.config import load_merged_config
                vis_cfg = load_merged_config().get("visibility", {})
            except Exception:
                pass
            vis_scores, occ_report = compute_visibility_scores(
                graph_dict_pre["nodes"],
                object_masks,
                occlusion_threshold=float(vis_cfg.get("occlusion_threshold", 0.15)),
            )
            for nid, vis in vis_scores.items():
                if G.has_node(nid):
                    G.nodes[nid].update(vis)
                    G.nodes[nid]["visibility"] = vis["visibility_score"]

        (output_dir / "occlusion_report.json").write_text(
            json.dumps(occ_report, indent=2), encoding="utf-8",
        )

        from perception.graph_validation import validate_graph_consistency
        consistency = validate_graph_consistency(self._builder.to_dict(G, image_path=str(image_path)))
        (output_dir / "graph_consistency_report.json").write_text(
            json.dumps(consistency, indent=2), encoding="utf-8",
        )

        from perception.uncertainty import propagate_node_uncertainty
        uncertainty_rows = []
        for nid in G.nodes:
            unc = propagate_node_uncertainty(dict(G.nodes[nid]))
            G.nodes[nid]["uncertainty"] = unc
            uncertainty_rows.append({"id": nid, **unc})
        with open(output_dir / "uncertainty_report.json", "w", encoding="utf-8") as f:
            json.dump({"nodes": uncertainty_rows}, f, indent=2)

        graph_dict = self._builder.to_dict(G, image_path=str(image_path))
        from counterfactual.visibility_prediction import build_counterfactual_report
        cf_report = build_counterfactual_report(graph_dict, [
            {"type": "visibility_on_removal", "subject": {"color": n.get("color"), "shape": n.get("shape")}}
            for n in graph_dict["nodes"][:3]
        ])
        with open(output_dir / "counterfactual_report.json", "w", encoding="utf-8") as f:
            json.dump(cf_report, f, indent=2)

        self.save_outputs(G, output_dir, str(image_path), skip_png=skip_visualization)
        return G

    @staticmethod
    def load_from_json(json_path: Path) -> dict:
        with open(json_path) as f:
            return json.load(f)
