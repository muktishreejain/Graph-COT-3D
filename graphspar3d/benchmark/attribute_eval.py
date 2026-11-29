"""
Per-attribute accuracy via Hungarian matching of predicted nodes to GT objects.

Uses GT pixel_coords vs predicted bbox centers (same convention as node recall).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir, resolve_eval_questions_path
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions

_MATCH_DIST_PX = 28.0
_ATTRS = ("shape", "color", "size")


def _pred_centroids(sg: dict) -> List[Tuple[str, float, float]]:
    out = []
    for n in sg.get("nodes", []):
        bb = n.get("bbox", [0, 0, 1, 1])
        cx = (float(bb[0]) + float(bb[2])) / 2.0
        cy = (float(bb[1]) + float(bb[3])) / 2.0
        out.append((n["id"], cx, cy, n))
    return out


def _gt_centroids(objects: List[dict]) -> List[Tuple[int, float, float, dict]]:
    return [
        (i, float(o["pixel_coords"][0]), float(o["pixel_coords"][1]), o)
        for i, o in enumerate(objects)
    ]


def _match_pairs(
    pred: List[Tuple[str, float, float, dict]],
    gt: List[Tuple[int, float, float, dict]],
    max_dist: float,
) -> List[Tuple[dict, dict]]:
    if not pred or not gt:
        return []
    n_p, n_g = len(pred), len(gt)
    cost = np.full((n_p, n_g), 1e6, dtype=np.float64)
    for i, (_, px, py, _) in enumerate(pred):
        for j, (_, gx, gy, _) in enumerate(gt):
            d = float(np.hypot(px - gx, py - gy))
            if d <= max_dist:
                cost[i, j] = d
    ri, cj = linear_sum_assignment(cost)
    pairs: List[Tuple[dict, dict]] = []
    for i, j in zip(ri, cj):
        if cost[i, j] < 1e5:
            pairs.append((pred[i][3], gt[j][3]))
    return pairs


def _node_attr(node: dict, key: str) -> str:
    if key == "size":
        return str(node.get("size") or node.get("size_prediction") or "unknown").lower()
    if key == "material":
        val = node.get("material_prediction") or node.get("material")
        if not val or val == "unknown":
            return "unsupported"
        return str(val).lower()
    if key == "color":
        return str(node.get("color_prediction") or node.get("color", "unknown")).lower()
    return str(node.get(key, "unknown")).lower()


def compute_attribute_accuracy(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    match_dist_px: float = _MATCH_DIST_PX,
    questions_path: Optional[Path] = None,
) -> dict:
    spatial_path = resolve_eval_questions_path(
        cfg, eval_dir=eval_dir, questions_override=questions_path,
    )
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    if scenes_path is None:
        raise FileNotFoundError("Scenes JSON required for attribute evaluation")
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    per_attr_correct = {k: 0 for k in _ATTRS}
    per_attr_total = {k: 0 for k in _ATTRS}
    per_attr_unsupported = {k: 0 for k in _ATTRS}
    matched_total = 0
    per_image: List[dict] = []

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        pred = _pred_centroids(sg)
        idx = by_image[image_fn][0].get("image_index")
        if idx is None:
            continue
        gt_objects = scenes_by_index[idx]["objects"]
        gt = _gt_centroids(gt_objects)
        pairs = _match_pairs(pred, gt, max_dist=match_dist_px)
        matched_total += len(pairs)
        row_attrs = {}
        for key in _ATTRS:
            correct = 0
            unsupported = 0
            for pnode, gobj in pairs:
                pv = _node_attr(pnode, key)
                gv = str(gobj.get(key, "unknown")).lower()
                if pv == "unsupported":
                    unsupported += 1
                    continue
                if pv == gv:
                    correct += 1
            counted = len(pairs) - unsupported
            per_attr_correct[key] += correct
            per_attr_total[key] += counted
            per_attr_unsupported[key] += unsupported
            row_attrs[key] = {
                "correct": correct,
                "counted": counted,
                "unsupported": unsupported,
                "accuracy": round(correct / max(counted, 1), 4) if counted else None,
            }
        per_image.append({
            "image_filename": image_fn,
            "image_index": idx,
            "matched_pairs": len(pairs),
            "attributes": row_attrs,
        })

    def _acc(key: str) -> Optional[float]:
        if per_attr_total[key] == 0:
            return None
        return round(per_attr_correct[key] / per_attr_total[key], 4)

    all_correct = sum(per_attr_correct.values())
    all_total = sum(per_attr_total.values())
    return {
        "num_images": len(per_image),
        "matched_object_pairs": matched_total,
        "match_dist_px": match_dist_px,
        "shape_accuracy": _acc("shape"),
        "color_accuracy": _acc("color"),
        "size_accuracy": _acc("size"),
        "attribute_accuracy": round(all_correct / max(all_total, 1), 4) if all_total else None,
        "unsupported_counts": {k: per_attr_unsupported[k] for k in _ATTRS},
        "per_image": per_image,
    }
