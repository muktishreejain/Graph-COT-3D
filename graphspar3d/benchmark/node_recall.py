#!/usr/bin/env python3
"""Compare predicted scene-graph nodes to GT objects with recall/precision metrics."""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir, resolve_eval_questions_path
from graphspar3d.benchmark.analysis.mask_association_strategies import MATCH_DIST_PX, PredMask, match_masks_to_gt_two_pass
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.utils.spatial_relations import load_masks_for_objects

_MATCH_DIST_PX = MATCH_DIST_PX


def _pred_centroids(sg: dict) -> List[Tuple[str, float, float]]:
    out = []
    for n in sg.get("nodes", []):
        bb = n.get("bbox", [0, 0, 1, 1])
        cx = (float(bb[0]) + float(bb[2])) / 2.0
        cy = (float(bb[1]) + float(bb[3])) / 2.0
        out.append((n["id"], cx, cy))
    return out


def _gt_centroids(objects: List[dict]) -> List[Tuple[int, float, float]]:
    return [(i, float(o["pixel_coords"][0]), float(o["pixel_coords"][1])) for i, o in enumerate(objects)]


def _match_objects(
    pred: List[Tuple[str, float, float]],
    gt: List[Tuple[int, float, float]],
    max_dist: float = _MATCH_DIST_PX,
) -> Tuple[int, int, int, List[dict]]:
    """Return tp, unmatched_pred, unmatched_gt, match_rows."""
    used_gt: set = set()
    used_pred: set = set()
    matches: List[dict] = []
    for pi, (pid, px, py) in enumerate(pred):
        best_gi, best_d = None, max_dist
        for gi, gx, gy in gt:
            if gi in used_gt:
                continue
            d = float(np.hypot(px - gx, py - gy))
            if d < best_d:
                best_d, best_gi = d, gi
        if best_gi is not None:
            used_gt.add(best_gi)
            used_pred.add(pi)
            matches.append({"pred_id": pid, "gt_index": best_gi, "distance_px": round(best_d, 2)})
    tp = len(matches)
    fp = len(pred) - tp
    fn = len(gt) - tp
    return tp, fp, fn, matches


def _load_scene_graph_pred_masks(folder: Path, sg: dict) -> List[PredMask]:
    """Build PredMask list for scene-graph nodes from saved stage-01 masks."""
    masks_path = folder / "01_masks" / "masks.json"
    if not masks_path.is_file():
        return []
    payload = json.loads(masks_path.read_text(encoding="utf-8"))
    masks_list = payload.get("masks", [])
    img_h, img_w = payload.get("image_size", [320, 480])
    node_ids = {n["id"] for n in sg.get("nodes", [])}
    masks_list = [m for m in masks_list if m["id"] in node_ids]
    if not masks_list:
        return []
    object_masks = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))
    return [
        PredMask(pred_id=m["id"], mask=object_masks[m["id"]], bbox=m["bbox"])
        for m in masks_list
        if m["id"] in object_masks
    ]


def _match_scene_graph_to_gt(
    folder: Path,
    sg: dict,
    gt_centroids: List[Tuple[int, float, float]],
    *,
    max_dist: float = _MATCH_DIST_PX,
    use_two_pass_association: bool = True,
) -> Tuple[int, int, int, List[dict]]:
    if use_two_pass_association:
        preds = _load_scene_graph_pred_masks(folder, sg)
        if preds:
            gt_points = [(gi, gx, gy) for gi, gx, gy in gt_centroids]
            return match_masks_to_gt_two_pass(preds, gt_points, max_dist=max_dist)
    pred_centroids = _pred_centroids(sg)
    return _match_objects(pred_centroids, gt_centroids, max_dist=max_dist)


def compute_node_recall(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    match_dist_px: float = _MATCH_DIST_PX,
    use_two_pass_association: bool = True,
    questions_path: Optional[Path] = None,
) -> dict:
    spatial_path = resolve_eval_questions_path(
        cfg, eval_dir=eval_dir, questions_override=questions_path,
    )
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    if scenes_path is None:
        raise FileNotFoundError("Scenes JSON required for node recall")
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    rows: List[dict] = []
    total_tp = total_fp = total_fn = 0
    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        qs = by_image[image_fn]
        idx = qs[0].get("image_index")
        if idx is None:
            continue
        gt_objects = scenes_by_index[idx]["objects"]
        gt_centroids = _gt_centroids(gt_objects)
        tp, fp, fn, matches = _match_scene_graph_to_gt(
            folder, sg, gt_centroids,
            max_dist=match_dist_px,
            use_two_pass_association=use_two_pass_association,
        )
        pred_centroids = _pred_centroids(sg)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        pred_n = len(pred_centroids)
        gt_n = len(gt_objects)
        recall = tp / gt_n if gt_n else 0.0
        precision = tp / pred_n if pred_n else 0.0
        duplicate_rate = fp / pred_n if pred_n else 0.0
        over_rate = 1.0 if pred_n > gt_n else 0.0
        under_rate = 1.0 if pred_n < gt_n else 0.0
        rows.append({
            "image_filename": image_fn,
            "image_index": idx,
            "pred_nodes": pred_n,
            "gt_objects": gt_n,
            "delta": pred_n - gt_n,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "object_recall": round(recall, 4),
            "object_precision": round(precision, 4),
            "over_detection": over_rate,
            "under_detection": under_rate,
            "duplicate_rate": round(duplicate_rate, 4),
            "matches": matches,
        })

    if not rows:
        return {"num_images": 0, "error": "no scene graphs found"}

    n = len(rows)
    agg_recall = total_tp / max(total_tp + total_fn, 1)
    agg_precision = total_tp / max(total_tp + total_fp, 1)
    return {
        "num_images": n,
        "aggregate": {
            "object_recall": round(agg_recall, 4),
            "object_precision": round(agg_precision, 4),
            "over_detection_rate": round(sum(r["over_detection"] for r in rows) / n, 4),
            "under_detection_rate": round(sum(r["under_detection"] for r in rows) / n, 4),
            "duplicate_rate": round(sum(r["duplicate_rate"] for r in rows) / n, 4),
            "mean_abs_count_error": round(sum(abs(r["delta"]) for r in rows) / n, 4),
            "exact_match_rate": round(sum(1 for r in rows if r["delta"] == 0) / n, 4),
        },
        "per_image": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Node recall / precision perception metrics")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="densefix")
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--match_dist_px", type=float, default=_MATCH_DIST_PX)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)
    report = compute_node_recall(
        eval_dir.resolve(), args.dataset, args.split, cfg,
        match_dist_px=args.match_dist_px,
    )
    out_path = eval_dir / "node_recall_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    legacy_path = eval_dir / "node_recall.json"
    legacy_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = report.get("aggregate", {k: v for k, v in report.items() if k != "per_image"})
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
