"""
OrdSpaR — Training Dataset
=============================
Reuses existing pipeline run outputs and `clevr/gt_scene_graph.py` as the
supervision source for `train_ordspar.py` — no new dataset format is
introduced, per instruction. Each training sample comes from a completed
Stage01-05 pipeline run directory (`objects_3d.json` + `masks.json` + a
cached `gt_scene_graph.json`, itself produced by the existing
`clevr/gt_scene_graph.py` when that run was originally generated) and is
matched to its GT objects by greedy nearest bbox-center matching.

Predicted object ids (assigned by SAM2 mask-discovery order) do not
correspond to GT ids (assigned by CLEVR's original object list order), so
id-string equality cannot be used for alignment — this mirrors the
greedy-nearest-centroid-with-threshold convention already used for
evaluation elsewhere in this repo (`scripts/check_node_recall.py`),
reimplemented locally here in ~15 lines rather than importing from a
`scripts/`-prefixed CLI module not intended as a stable library API.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from models.dinov2_encoder import Dinov2Encoder
from ordspar.node_encoder import ObjectFeatureBundle
from ordspar.pipeline_adapter import build_object_feature_bundles

logger = logging.getLogger(__name__)

# Mirrors scripts/check_node_recall.py's MATCH_DIST_PX convention.
DEFAULT_MATCH_THRESHOLD_PX = 28.0


def _bbox_center(bbox: Sequence[float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def match_by_bbox_center(
    pred_bboxes: Sequence[Sequence[float]],
    gt_bboxes: Sequence[Sequence[float]],
    max_dist_px: float = DEFAULT_MATCH_THRESHOLD_PX,
) -> List[Tuple[int, int]]:
    """Greedy nearest bbox-center matching, thresholded — the core
    algorithm shared by `match_bundles_to_gt` (training-time, matches
    `ObjectFeatureBundle`s to GT) and `evaluate_ordspar.py` (eval-time,
    matches decoded `scene_graph.json` prediction nodes to GT nodes for
    calibration). Both sides are plain `[x1, y1, x2, y2]` sequences so
    either caller can pass its own dicts'/dataclasses' `bbox` field
    without wrapping.

    Returns:
        List of (pred_index, gt_index) pairs, closest-first, each index
        used at most once.
    """
    pred_centers = [_bbox_center(b) for b in pred_bboxes]
    gt_centers = [_bbox_center(b) for b in gt_bboxes]

    candidates = []
    for pi, pc in enumerate(pred_centers):
        for gi, gc in enumerate(gt_centers):
            dist = ((pc[0] - gc[0]) ** 2 + (pc[1] - gc[1]) ** 2) ** 0.5
            if dist <= max_dist_px:
                candidates.append((dist, pi, gi))
    candidates.sort(key=lambda c: c[0])

    used_pred, used_gt = set(), set()
    matches: List[Tuple[int, int]] = []
    for _dist, pi, gi in candidates:
        if pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        matches.append((pi, gi))
    return matches


def match_bundles_to_gt(
    bundles: Sequence[ObjectFeatureBundle],
    gt_nodes: Sequence[dict],
    max_dist_px: float = DEFAULT_MATCH_THRESHOLD_PX,
) -> List[Tuple[int, int]]:
    """Greedy nearest bbox-center matching between predicted object bundles
    and GT scene-graph nodes, thresholded (see `match_by_bbox_center`).

    Returns:
        List of (bundle_index, gt_index) pairs, closest-first, each index
        used at most once. Unmatched predicted objects (false positives)
        and unmatched GT objects (false negatives / missed detections) are
        simply omitted — training only supervises objects both perception
        and CLEVR agree exist.
    """
    return match_by_bbox_center([b.bbox for b in bundles], [n["bbox"] for n in gt_nodes], max_dist_px)


@dataclass
class SceneSample:
    """One training example: matched predicted bundles + aligned GT,
    both length N (the number of matched objects, not the raw detection
    or GT object count)."""

    image_dir: Path
    bundles: List[ObjectFeatureBundle]
    gt_nodes: List[dict]
    gt_adjacency: Dict[Tuple[int, int], set]
    image_size: Tuple[int, int]
    gt_visibility: List[float]


def find_run_image_dirs(run_root: Path) -> List[Path]:
    """Enumerate per-image directories under a completed pipeline run root
    that carry everything OrdSpaR training needs."""
    run_root = Path(run_root)
    dirs = []
    for image_dir in sorted(run_root.glob("image_*")):
        if not image_dir.is_dir():
            continue
        if (
            (image_dir / "03_geometry" / "objects_3d.json").exists()
            and (image_dir / "01_masks" / "masks.json").exists()
            and (image_dir / "gt_scene_graph.json").exists()
        ):
            dirs.append(image_dir)
    return dirs


class OrdSpaRSceneDataset(Dataset):
    """One sample per completed pipeline-run image directory. Reuses:
      - `objects_3d.json` / `masks.json` (already-computed frozen-perception
        outputs) via `ordspar.pipeline_adapter.build_object_feature_bundles`
      - `gt_scene_graph.json` (already produced by `clevr/gt_scene_graph.py`)
        as the supervision target
      - `perception/visibility.py::compute_visibility_scores` for the
        VisibilityHead's training target — the same mask-overlap + depth
        measurement `Stage05SceneGraph`'s heuristic backend already uses.

    `dinov2_encoder` must already have `load_model()` called (frozen — no
    gradients, feature extraction only); it is shared across all samples.
    """

    def __init__(
        self,
        run_roots: Sequence[Path],
        dinov2_encoder: Dinov2Encoder,
        match_threshold_px: float = DEFAULT_MATCH_THRESHOLD_PX,
    ):
        self.dinov2_encoder = dinov2_encoder
        self.match_threshold_px = match_threshold_px
        self.image_dirs: List[Path] = []
        for root in run_roots:
            found = find_run_image_dirs(Path(root))
            if not found:
                logger.warning("[OrdSpaR] no usable image dirs found under %s", root)
            self.image_dirs.extend(found)
        if not self.image_dirs:
            raise ValueError(f"No usable pipeline run image directories found under {list(run_roots)}")

    def __len__(self) -> int:
        return len(self.image_dirs)

    def __getitem__(self, idx: int) -> Optional[SceneSample]:
        image_dir = self.image_dirs[idx]
        masks_dir = image_dir / "01_masks"
        geometry_dir = image_dir / "03_geometry"

        with open(geometry_dir / "objects_3d.json", encoding="utf-8") as f:
            objects_3d = json.load(f)["objects"]
        with open(masks_dir / "masks.json", encoding="utf-8") as f:
            masks_json = json.load(f)
        image_size = tuple(masks_json.get("image_size", [480, 320]))
        mask_meta_by_id = {m["id"]: m for m in masks_json.get("masks", [])}

        with open(image_dir / "gt_scene_graph.json", encoding="utf-8") as f:
            gt_graph = json.load(f)

        bundles_all = build_object_feature_bundles(objects_3d, masks_dir, self.dinov2_encoder, mask_meta_by_id)
        matches = match_bundles_to_gt(bundles_all, gt_graph["nodes"], self.match_threshold_px)
        if len(matches) < 2:
            logger.warning("[OrdSpaR] %s: fewer than 2 matched objects, skipping sample", image_dir)
            return None

        bundles = [bundles_all[pi] for pi, _gi in matches]
        gt_nodes = [gt_graph["nodes"][gi] for _pi, gi in matches]

        matched_gt_ids = {gt_graph["nodes"][gi]["id"]: i for i, (_pi, gi) in enumerate(matches)}
        gt_adjacency: Dict[Tuple[int, int], set] = {}
        for edge in gt_graph.get("edges", []):
            si = matched_gt_ids.get(edge["source"])
            ti = matched_gt_ids.get(edge["target"])
            if si is None or ti is None:
                continue
            gt_adjacency.setdefault((si, ti), set()).add(edge["relation"])

        gt_visibility = self._compute_gt_visibility(bundles, masks_json, masks_dir, image_size)

        return SceneSample(
            image_dir=image_dir,
            bundles=bundles,
            gt_nodes=gt_nodes,
            gt_adjacency=gt_adjacency,
            image_size=image_size,
            gt_visibility=gt_visibility,
        )

    @staticmethod
    def _compute_gt_visibility(bundles, masks_json, masks_dir, image_size) -> List[float]:
        from perception.visibility import compute_visibility_scores
        from utils.spatial_relations import load_masks_for_objects

        object_masks = load_masks_for_objects(masks_json.get("masks", []), masks_dir, image_size)
        pseudo_nodes = [{"id": b.object_id, "centroid": list(b.centroid)} for b in bundles]
        vis_scores, _report = compute_visibility_scores(pseudo_nodes, object_masks)
        return [float(vis_scores.get(b.object_id, {}).get("visibility_score", 1.0)) for b in bundles]


def encode_targets(sample: SceneSample, device: Optional[torch.device] = None) -> Dict[str, object]:
    """SceneSample -> GT tensors, ready for `ordspar.losses.compute_total_loss`."""
    from models.color_classifier import CLEVR_COLORS
    from models.material_classifier import CLEVR_MATERIALS
    from models.shape_classifier import CLEVR_SHAPES
    from ordspar.heads import CLEVR_SIZES

    vocabs = {"shape": CLEVR_SHAPES, "color": CLEVR_COLORS, "material": CLEVR_MATERIALS, "size": CLEVR_SIZES}
    n = len(sample.gt_nodes)

    gt_labels: Dict[str, torch.Tensor] = {}
    for attr_name, vocab in vocabs.items():
        idx = [vocab.index(node[attr_name]) if node.get(attr_name) in vocab else 0 for node in sample.gt_nodes]
        gt_labels[attr_name] = torch.tensor(idx, dtype=torch.long, device=device)

    gt_lat = torch.tensor([float(node["centroid"][0]) for node in sample.gt_nodes], dtype=torch.float32, device=device)
    gt_depth = torch.tensor([float(node["centroid"][2]) for node in sample.gt_nodes], dtype=torch.float32, device=device)

    gt_occludes = torch.zeros(n, n, dtype=torch.float32, device=device)
    gt_occluded_by = torch.zeros(n, n, dtype=torch.float32, device=device)
    for (i, j), relations in sample.gt_adjacency.items():
        if "occludes" in relations:
            gt_occludes[i, j] = 1.0
        if "occluded_by" in relations:
            gt_occluded_by[i, j] = 1.0

    gt_visibility = torch.tensor(sample.gt_visibility, dtype=torch.float32, device=device)

    return {
        "attributes": gt_labels,
        "lat": gt_lat,
        "depth": gt_depth,
        "occludes": gt_occludes,
        "occluded_by": gt_occluded_by,
        "visibility": gt_visibility,
    }


def collate_scene_sample(batch: List[Optional[SceneSample]]) -> Optional[SceneSample]:
    """`train_ordspar.py` trains one scene per step — `ordspar/graph_transformer.py`'s
    docstring already defers batching variable-N-object scenes to the
    training loop (gradient accumulation, not padding). This collate_fn
    just unwraps the batch_size=1 singleton."""
    return batch[0] if batch else None
