"""Deep analysis of full-object false positives and counterfactual suppression."""

from __future__ import annotations

import json
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from graphspar3d.benchmark.analysis.extra_node_analysis import (
    _load_folder_data,
    _save_visualization,
    classify_extra_node,
    collect_extra_nodes,
)
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.node_recall import _gt_centroids, _match_objects, _pred_centroids

_MATCH_DIST_PX = 28.0

ORIGIN_STAGES = (
    "sam_proposal_generation",
    "sam_mask_scoring",
    "dino_grounding",
    "geometry_lifting",
    "object_registration",
    "scene_graph_insertion",
)

CLUSTER_NAMES = (
    "duplicate_label_near_gt",
    "duplicate_label_far",
    "novel_label_near_gt",
    "novel_label_far",
    "low_sam_margin",
)


@dataclass
class FullObjectFP:
    image_filename: str
    image_index: int
    object_id: str
    sam_proposal_id: str
    sam_score: float
    confidence: float
    shape_prediction: str
    color_prediction: str
    depth_z: float
    geometry_reliability: float
    dist_to_nearest_gt_px: float
    nearest_gt_label: str
    label_duplicates_gt: bool
    cluster: str
    primary_origin: str
    origin_scores: Dict[str, float]
    features: Dict[str, Any]


def _nearest_gt(
    px: float,
    py: float,
    gt_objects: List[dict],
) -> Tuple[float, str, bool]:
    best_d, best_label, best_match = float("inf"), "?", False
    for obj in gt_objects:
        gx, gy, _ = obj["pixel_coords"]
        d = float(np.hypot(px - gx, py - gy))
        if d < best_d:
            best_d = d
            best_label = f"{obj['size']} {obj['color']} {obj['shape']}"
            best_match = (
                obj.get("color") == _color_from_label(obj)
                and obj.get("shape") == _shape_from_label(obj)
            )
    return best_d, best_label, best_match


def _color_from_label(obj: dict) -> str:
    return str(obj.get("color", ""))


def _shape_from_label(obj: dict) -> str:
    return str(obj.get("shape", ""))


def _label_tuple(color: str, shape: str) -> Tuple[str, str]:
    return color.lower(), shape.lower()


def _load_color_sources(folder: Path) -> Dict[str, str]:
    path = folder / "02_attributes" / "color_eval.json"
    if not path.is_file():
        return {}
    return {k: v.get("color_source", "unknown") for k, v in json.loads(path.read_text(encoding="utf-8")).items()}


def _cluster_fp(
    dist_gt: float,
    label_dup: bool,
    sam_score: float,
    *,
    near_thresh: float = 70.0,
    low_sam_thresh: float = 0.86,
) -> str:
    if sam_score < low_sam_thresh:
        return "low_sam_margin"
    near = dist_gt <= near_thresh
    if label_dup:
        return "duplicate_label_near_gt" if near else "duplicate_label_far"
    return "novel_label_near_gt" if near else "novel_label_far"


def _attribute_origin(
    *,
    sam_score: float,
    sam_tp_median: float,
    geometry_reliability: float,
    in_depth_split: bool,
    label_duplicates_nearest_gt: bool,
    color_source: str,
    shape_source: str,
    dist_gt: float,
) -> Tuple[str, Dict[str, float]]:
    """Assign primary pipeline stage responsible for phantom surviving to scene graph."""
    scores: Dict[str, float] = {s: 0.0 for s in ORIGIN_STAGES}

    # Every phantom mask originates from SAM AMG discovery.
    scores["sam_proposal_generation"] = 1.0

    if sam_score < sam_tp_median - 0.03:
        scores["sam_mask_scoring"] += 2.5
    elif sam_score < sam_tp_median:
        scores["sam_mask_scoring"] += 1.0

    if in_depth_split or geometry_reliability < 0.62:
        scores["geometry_lifting"] += 2.0

    if label_duplicates_nearest_gt and dist_gt < 90:
        scores["dino_grounding"] += 2.5
    if color_source in ("clevr_dinov2", "dinov2") or shape_source in ("dinov2", "classifier_strong"):
        scores["dino_grounding"] += 0.5

    # Downstream stages never create masks; they only pass through.
    scores["object_registration"] = 0.25
    scores["scene_graph_insertion"] = 0.25

    # Primary = stage that most likely should have rejected / where failure manifests.
    if scores["sam_mask_scoring"] >= 2.0 and sam_score < sam_tp_median:
        primary = "sam_mask_scoring"
    elif scores["geometry_lifting"] >= 2.0:
        primary = "geometry_lifting"
    elif scores["dino_grounding"] >= 2.5:
        primary = "dino_grounding"
    else:
        primary = "sam_proposal_generation"

    return primary, scores


def collect_full_object_fps(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    *,
    sam_tp_median: float = 0.92,
) -> List[FullObjectFP]:
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    extras = collect_extra_nodes(eval_dir, scenes_by_index, image_filenames, limit=10_000)
    fps: List[FullObjectFP] = []

    for node in extras:
        if node.category != "full_object_false_positive":
            continue
        folder = eval_dir / image_folder_name(node.image_filename)
        data = _load_folder_data(folder)
        if data is None:
            continue

        idx = filename_to_index[node.image_filename]
        gt_objects = scenes_by_index[idx]["objects"]
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        pred_centroids = _pred_centroids(sg)
        px, py = next((cx, cy) for pid, cx, cy in pred_centroids if pid == node.object_id)

        dist_gt, nearest_label, _ = _nearest_gt(px, py, gt_objects)
        attr = data["attrs"].get(node.object_id, {})
        obj3d = data["objects_3d"].get(node.object_id, {})
        mmeta = data["masks_by_id"].get(node.object_id, {})
        color_sources = _load_color_sources(folder)

        color = str(attr.get("color_prediction") or attr.get("color", "?"))
        shape = str(attr.get("classifier_shape") or attr.get("shape", "?"))
        nearest_parts = nearest_label.split()
        label_dup = (
            len(nearest_parts) >= 3
            and color.lower() == nearest_parts[1].lower()
            and shape.lower() == nearest_parts[2].lower()
        )

        feat = node.features
        cluster = _cluster_fp(dist_gt, label_dup, node.sam_score)
        primary, origin_scores = _attribute_origin(
            sam_score=node.sam_score,
            sam_tp_median=sam_tp_median,
            geometry_reliability=float(obj3d.get("geometry_reliability", 0.5)),
            in_depth_split=bool(feat.get("in_depth_split")),
            label_duplicates_nearest_gt=label_dup,
            color_source=color_sources.get(node.object_id, "unknown"),
            shape_source=str(attr.get("shape_source", "unknown")),
            dist_gt=dist_gt,
        )

        conf = attr.get("confidence", {})
        overall = float(conf.get("overall", 0.5)) if isinstance(conf, dict) else float(conf or 0.5)

        fps.append(FullObjectFP(
            image_filename=node.image_filename,
            image_index=idx,
            object_id=node.object_id,
            sam_proposal_id=node.object_id,
            sam_score=node.sam_score,
            confidence=overall,
            shape_prediction=shape,
            color_prediction=color,
            depth_z=node.depth_z,
            geometry_reliability=float(obj3d.get("geometry_reliability", 0.5)),
            dist_to_nearest_gt_px=round(dist_gt, 2),
            nearest_gt_label=nearest_label,
            label_duplicates_gt=label_dup,
            cluster=cluster,
            primary_origin=primary,
            origin_scores=origin_scores,
            features={
                **feat,
                "sam_discovery": json.loads((folder / "01_masks" / "masks.json").read_text(encoding="utf-8")).get("discovery", "sam2_amg"),
                "color_source": color_sources.get(node.object_id, "unknown"),
                "shape_source": attr.get("shape_source"),
                "mask_area": mmeta.get("mask_area", feat.get("mask_area")),
            },
        ))

    fps.sort(key=lambda x: (-x.confidence, -x.sam_score))
    return fps


def analyze_full_object_fps(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    out_dir: Path,
    *,
    max_examples: int = 100,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "visualizations"

    # Calibrate SAM median from matched nodes.
    filename_to_index = {s["image_filename"]: idx for idx, s in scenes_by_index.items()}
    sam_matched: List[float] = []
    for image_fn in image_filenames[:100]:
        folder = eval_dir / image_folder_name(image_fn)
        masks_path = folder / "01_masks" / "masks.json"
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        idx = filename_to_index.get(image_fn)
        if idx is None or not masks_path.is_file() or not sg_path.is_file():
            continue
        masks_by_id = {m["id"]: m for m in json.loads(masks_path.read_text(encoding="utf-8"))["masks"]}
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        gt = scenes_by_index[idx]["objects"]
        _, _, _, matches = _match_objects(_pred_centroids(sg), _gt_centroids(gt))
        for m in matches:
            if m["pred_id"] in masks_by_id:
                sam_matched.append(float(masks_by_id[m["pred_id"]].get("sam_score", 0.9)))
    sam_tp_median = float(np.median(sam_matched)) if sam_matched else 0.92

    fps = collect_full_object_fps(
        eval_dir, scenes_by_index, image_filenames, sam_tp_median=sam_tp_median,
    )

    cluster_counts = Counter(f.cluster for f in fps)
    origin_counts = Counter(f.primary_origin for f in fps)
    total = len(fps)

    cluster_stats = {}
    for name in CLUSTER_NAMES:
        group = [f for f in fps if f.cluster == name]
        n = len(group)
        cluster_stats[name] = {
            "count": n,
            "percentage": round(100.0 * n / max(total, 1), 2),
            "avg_sam_score": round(float(np.mean([g.sam_score for g in group])), 4) if group else 0,
            "avg_dist_gt_px": round(float(np.mean([g.dist_to_nearest_gt_px for g in group])), 2) if group else 0,
            "label_duplicate_rate": round(sum(1 for g in group if g.label_duplicates_gt) / max(n, 1), 4),
        }

    origin_stats = {}
    for stage in ORIGIN_STAGES:
        group = [f for f in fps if f.primary_origin == stage]
        n = len(group)
        origin_stats[stage] = {
            "count": n,
            "percentage": round(100.0 * n / max(total, 1), 2),
            "avg_sam_score": round(float(np.mean([g.sam_score for g in group])), 4) if group else 0,
            "avg_confidence": round(float(np.mean([g.confidence for g in group])), 4) if group else 0,
        }

    records = []
    for rank, f in enumerate(fps, 1):
        records.append({
            "rank": rank,
            "image_filename": f.image_filename,
            "image_index": f.image_index,
            "object_id": f.object_id,
            "sam_proposal_id": f.sam_proposal_id,
            "sam_score": f.sam_score,
            "confidence": f.confidence,
            "shape_prediction": f.shape_prediction,
            "color_prediction": f.color_prediction,
            "depth_z": f.depth_z,
            "geometry_reliability": f.geometry_reliability,
            "dist_to_nearest_gt_px": f.dist_to_nearest_gt_px,
            "nearest_gt_label": f.nearest_gt_label,
            "label_duplicates_gt": f.label_duplicates_gt,
            "cluster": f.cluster,
            "primary_origin": f.primary_origin,
            "origin_scores": f.origin_scores,
            "features": f.features,
        })

    # Visual examples
    by_cluster: Dict[str, List[FullObjectFP]] = defaultdict(list)
    for f in fps:
        by_cluster[f.cluster].append(f)
    example_fps: List[FullObjectFP] = []
    non_empty = [(c, by_cluster[c]) for c in CLUSTER_NAMES if by_cluster[c]]
    pool = sum(len(g) for _, g in non_empty)
    for cluster, group in non_empty:
        n_take = max(1, round(max_examples * len(group) / pool))
        example_fps.extend(group[:n_take])
    example_fps = example_fps[:max_examples]

    for i, f in enumerate(example_fps):
        folder = eval_dir / image_folder_name(f.image_filename)
        data = _load_folder_data(folder)
        if not data:
            continue
        from graphspar3d.benchmark.analysis.extra_node_analysis import ExtraNode
        node = ExtraNode(
            image_filename=f.image_filename,
            image_index=f.image_index,
            object_id=f.object_id,
            pred_label=f"{f.features.get('pred_size', '?')} {f.color_prediction} {f.shape_prediction}",
            mask_area=int(f.features.get("mask_area", 0)),
            sam_score=f.sam_score,
            confidence=f.confidence,
            depth_z=f.depth_z,
            depth_std=float(f.features.get("depth_std", 0)),
            category="full_object_false_positive",
            features={**f.features, "rationale": f"cluster={f.cluster} origin={f.primary_origin} dist_gt={f.dist_to_nearest_gt_px}px"},
        )
        out_viz = viz_dir / f"{i:03d}_{f.cluster}_{f.object_id}.png"
        _save_visualization(node, data, out_viz)
        # Add origin annotation
        try:
            img = Image.open(out_viz).convert("RGB")
            draw = ImageDraw.Draw(img)
            draw.text((10, img.height - 24), f"origin={f.primary_origin} sam={f.sam_score:.3f}", fill=(255, 220, 80))
            img.save(out_viz)
        except OSError:
            pass

    dominant_origin = origin_counts.most_common(1)[0] if origin_counts else ("unknown", 0)
    dominant_cluster = cluster_counts.most_common(1)[0] if cluster_counts else ("unknown", 0)
    label_dup_rate = sum(1 for f in fps if f.label_duplicates_gt) / max(total, 1)

    interpretation = {
        "mask_creation_stage": "sam_proposal_generation",
        "mask_creation_pct": 100.0,
        "dominant_survival_failure": dominant_origin[0],
        "dominant_survival_failure_pct": round(100.0 * dominant_origin[1] / max(total, 1), 2),
        "dominant_cluster": dominant_cluster[0],
        "summary": (
            f"All {total} full-object false positives are SAM AMG masks (proposal id = object id, "
            f"discovery=sam2_amg). **Mask creation is 100% SAM proposal generation** — no downstream "
            f"stage invents new spatial detections. The dominant survival failure is "
            f"**{dominant_origin[0].replace('_', ' ')}** ({100.0 * dominant_origin[1] / max(total, 1):.1f}%): "
            f"spurious compact regions pass SAM NMS/scoring. DINO/HSV then assigns plausible labels "
            f"(duplicate-label rate {label_dup_rate:.1%}), making {origin_counts.get('dino_grounding', 0)} phantoms "
            f"indistinguishable from real objects for count queries. Largest cluster: "
            f"{dominant_cluster[0]} ({100.0 * dominant_cluster[1] / max(total, 1):.1f}%). "
            f"Geometry lifting, object registration, and scene-graph insertion only pass masks through."
        ),
        "creation_vs_labeling": {
            "masks_created_by": "sam_proposal_generation (100%)",
            "downstream_passthrough": ["geometry_lifting", "object_registration", "scene_graph_insertion"],
            "labeling_confounds_executor": "dino_grounding",
        },
    }

    return {
        "total_full_object_fps": total,
        "sam_tp_median_score": round(sam_tp_median, 4),
        "cluster_counts": dict(cluster_counts),
        "cluster_stats": cluster_stats,
        "origin_counts": dict(origin_counts),
        "origin_stats": origin_stats,
        "label_duplicate_count": sum(1 for f in fps if f.label_duplicates_gt),
        "interpretation": interpretation,
        "records": records,
        "visualization_count": len(example_fps),
        "visualization_dir": str(viz_dir),
    }


def classify_extra_nodes_by_image(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
) -> Dict[str, Dict[str, Set[str]]]:
    """Return per-image sets of object ids by suppression category."""
    extras = collect_extra_nodes(eval_dir, scenes_by_index, image_filenames, limit=10_000)
    by_image: Dict[str, Dict[str, Set[str]]] = defaultdict(lambda: {
        "background_fragment": set(),
        "full_object_false_positive": set(),
        "other_extra": set(),
    })
    for node in extras:
        bucket = node.category if node.category in ("background_fragment", "full_object_false_positive") else "other_extra"
        by_image[node.image_filename][bucket].add(node.object_id)
    return dict(by_image)


def remove_nodes_and_rebuild_scene_graph(
    image_folder: Path,
    remove_ids: Set[str],
    cfg: dict,
    *,
    config_dir: Optional[Path] = None,
) -> dict:
    """Remove nodes from stages 01-03 artifacts and rebuild scene graph."""
    image_folder = image_folder.resolve()
    if not remove_ids:
        return {"removed": [], "nodes_after": 0}

    geom_path = image_folder / "03_geometry" / "objects_3d.json"
    attr_path = image_folder / "02_attributes" / "attributes.json"
    masks_json_path = image_folder / "01_masks" / "masks.json"

    lift_data = json.loads(geom_path.read_text(encoding="utf-8"))
    attr_payload = json.loads(attr_path.read_text(encoding="utf-8"))
    masks_payload = json.loads(masks_json_path.read_text(encoding="utf-8"))
    masks_list = masks_payload.get("masks", [])

    objects_3d = {k: v for k, v in lift_data.get("objects", {}).items() if k not in remove_ids}
    refined = [a for a in attr_payload.get("objects", []) if a["id"] not in remove_ids]
    masks_list = [m for m in masks_list if m["id"] not in remove_ids]

    lift_data["objects"] = objects_3d
    geom_path.write_text(json.dumps(lift_data, indent=2), encoding="utf-8")
    attr_payload["objects"] = refined
    attr_path.write_text(json.dumps(attr_payload, indent=2), encoding="utf-8")
    masks_payload["masks"] = masks_list
    masks_json_path.write_text(json.dumps(masks_payload, indent=2), encoding="utf-8")

    image_path = image_folder / "image.png"
    if not image_path.is_file():
        ip = lift_data.get("image_path")
        if ip:
            image_path = Path(ip)

    from graphspar3d.pipeline_io.config import load_merged_config
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph
    from graphspar3d.utils.spatial_relations import load_masks_for_objects

    img_h, img_w = masks_payload.get("image_size", [320, 480])
    object_masks = load_masks_for_objects(masks_list, image_folder / "01_masks", (img_h, img_w))

    merged = load_merged_config(config_dir) if config_dir else cfg
    sg_cfg = merged.get("scene_graph", {})
    sg_dir = image_folder / "05_scene_graph"
    sg_dir.mkdir(parents=True, exist_ok=True)

    stage05 = Stage05SceneGraph(**{k: v for k, v in sg_cfg.items() if k != "enabled"})
    attr_by_id = {a["id"]: a for a in refined}
    G = stage05.run_inference(objects_3d, image_folder / "01_masks", object_attributes=attr_by_id)
    sg_path = stage05.save_outputs(G, sg_dir, str(image_path), skip_png=True)
    if sg_path.is_file():
        (image_folder / "scene_graph.json").write_text(sg_path.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "removed": sorted(remove_ids),
        "nodes_after": len(objects_3d),
        "scene_graph_path": str(sg_path),
    }


def run_suppression_scenario(
    source_eval_dir: Path,
    target_eval_dir: Path,
    image_filenames: List[str],
    remove_by_image: Dict[str, Dict[str, Set[str]]],
    remove_categories: Set[str],
    cfg: dict,
    *,
    config_dir: Path,
    force: bool = False,
) -> dict:
    target_eval_dir.mkdir(parents=True, exist_ok=True)
    total_removed = 0
    images_touched = 0

    for image_fn in image_filenames:
        src = source_eval_dir / image_folder_name(image_fn)
        dst = target_eval_dir / image_folder_name(image_fn)
        if not src.is_dir():
            continue
        if dst.exists() and force:
            shutil.rmtree(dst)
        if not dst.exists():
            shutil.copytree(src, dst)

        cats = remove_by_image.get(image_fn, {})
        remove_ids: Set[str] = set()
        for cat in remove_categories:
            remove_ids.update(cats.get(cat, set()))

        if remove_ids:
            images_touched += 1
            total_removed += len(remove_ids)
            remove_nodes_and_rebuild_scene_graph(dst, remove_ids, cfg, config_dir=config_dir)

    return {
        "scenario_remove_categories": sorted(remove_categories),
        "images_processed": len(image_filenames),
        "images_touched": images_touched,
        "total_nodes_removed": total_removed,
    }
