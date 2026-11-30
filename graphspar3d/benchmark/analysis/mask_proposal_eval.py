"""Evaluate mask-proposal recall vs GT objects (stage-01 centroids)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from graphspar3d.benchmark.analysis.mask_association_strategies import (
    MATCH_DIST_PX,
    PredMask,
    match_masks_to_gt,
    match_masks_to_gt_two_pass,
)
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.node_recall import _gt_centroids, _match_objects
from graphspar3d.utils.spatial_relations import load_masks_for_objects


def _load_pred_masks(folder: Path, stage: str) -> Tuple[List[PredMask], List[Tuple[str, float, float]]]:
    """Load PredMask list and legacy bbox-centroid list from eval artifacts."""
    if stage == "05_scene_graph":
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            return [], []
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        legacy = [
            (n["id"], (float(n["bbox"][0]) + float(n["bbox"][2])) / 2,
             (float(n["bbox"][1]) + float(n["bbox"][3])) / 2)
            for n in sg.get("nodes", [])
        ]
        return [], legacy

    masks_path = folder / stage / "masks.json"
    if not masks_path.is_file():
        return [], []
    payload = json.loads(masks_path.read_text(encoding="utf-8"))
    masks_list = payload.get("masks", [])
    img_h, img_w = payload.get("image_size", [320, 480])
    object_masks = load_masks_for_objects(masks_list, folder / stage, (img_h, img_w))
    preds = [
        PredMask(pred_id=m["id"], mask=object_masks[m["id"]], bbox=m["bbox"])
        for m in masks_list
        if m["id"] in object_masks
    ]
    legacy = [
        (m["id"], (float(m["bbox"][0]) + float(m["bbox"][2])) / 2,
         (float(m["bbox"][1]) + float(m["bbox"][3])) / 2)
        for m in masks_list
    ]
    return preds, legacy


def compute_mask_proposal_recall(
    eval_dir: Path,
    scenes_by_index: Dict[int, dict],
    image_filenames: List[str],
    *,
    match_dist_px: float = MATCH_DIST_PX,
    stage: str = "01_masks",
    use_two_pass_association: bool = True,
) -> dict:
    """
    Compare mask centroids to GT pixel_coords.

    stage: subdirectory under each image folder ('01_masks' or use scene graph via '05_scene_graph').
    use_two_pass_association: pass-1 bbox centroid, pass-2 visible-mask centroid (strategy D).
    """
    rows: List[dict] = []
    total_tp = total_fp = total_fn = 0
    missed_examples: List[dict] = []

    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        preds, legacy_pred = _load_pred_masks(folder, stage)
        if not legacy_pred and not preds:
            continue

        scene = None
        for idx, s in scenes_by_index.items():
            if s.get("image_filename") == image_fn:
                scene = s
                break
        if scene is None:
            continue

        gt_objects = scene["objects"]
        gt_centroids = _gt_centroids(gt_objects)
        gt_points = [(gi, gx, gy) for gi, gx, gy in gt_centroids]

        if use_two_pass_association and preds:
            tp, fp, fn, matches = match_masks_to_gt_two_pass(preds, gt_points, max_dist=match_dist_px)
            pred_for_dist = [
                (p.pred_id, *(
                    (float(p.bbox[0]) + float(p.bbox[2])) / 2,
                     (float(p.bbox[1]) + float(p.bbox[3])) / 2,
                ))
                for p in preds
            ]
        else:
            pred_for_dist = legacy_pred
            tp, fp, fn, matches = _match_objects(pred_for_dist, gt_centroids, max_dist=match_dist_px)
        total_tp += tp
        total_fp += fp
        total_fn += fn

        matched_gt = {m["gt_index"] for m in matches}
        for gi, obj in enumerate(gt_objects):
            if gi in matched_gt:
                continue
            px, py, pz = obj["pixel_coords"]
            dists = [
                float(np.hypot(px - pcx, py - pcy))
                for _, pcx, pcy in pred_for_dist
            ]
            missed_examples.append({
                "image_filename": image_fn,
                "gt_index": gi,
                "label": f"{obj['size']} {obj['color']} {obj['shape']}",
                "size": obj["size"],
                "nearest_pred_dist_px": round(min(dists), 2) if dists else 999.0,
            })

        pred_n, gt_n = len(pred_for_dist), len(gt_objects)
        rows.append({
            "image_filename": image_fn,
            "pred_masks": pred_n,
            "gt_objects": gt_n,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "object_recall": round(tp / gt_n, 4) if gt_n else 0.0,
            "object_precision": round(tp / pred_n, 4) if pred_n else 0.0,
            "over_detection": pred_n > gt_n,
            "under_detection": pred_n < gt_n,
        })

    n = len(rows)
    if n == 0:
        return {"num_images": 0, "error": "no masks found"}

    agg_recall = total_tp / max(total_tp + total_fn, 1)
    agg_precision = total_tp / max(total_tp + total_fp, 1)
    return {
        "stage": stage,
        "num_images": n,
        "match_dist_px": match_dist_px,
        "association": "two_pass_visible_centroid" if use_two_pass_association else "bbox_centroid",
        "aggregate": {
            "object_recall": round(agg_recall, 4),
            "object_precision": round(agg_precision, 4),
            "over_detection_rate": round(sum(r["over_detection"] for r in rows) / n, 4),
            "under_detection_rate": round(sum(r["under_detection"] for r in rows) / n, 4),
            "mean_pred_count": round(sum(r["pred_masks"] for r in rows) / n, 3),
            "mean_gt_count": round(sum(r["gt_objects"] for r in rows) / n, 3),
            "total_missed_gt": total_fn,
            "total_extra_pred": total_fp,
        },
        "missed_gt_examples": sorted(missed_examples, key=lambda m: -m["nearest_pred_dist_px"])[:100],
        "per_image": rows,
    }
