#!/usr/bin/env python3
"""Confusion matrices + misclassified examples for size/material attributes."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.attribute_eval import _gt_centroids, _match_pairs, _node_attr, _pred_centroids
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.size_score import compute_size_score


def _confusion(pairs: List[Tuple[str, str]]) -> Dict[str, Dict[str, int]]:
    cm: Dict[str, Counter] = defaultdict(Counter)
    for gt, pred in pairs:
        cm[gt][pred] += 1
    return {g: dict(c) for g, c in cm.items()}


def _metric_3d(extent) -> float:
    if not extent or len(extent) < 2:
        return 0.0
    return float(max(abs(float(extent[0])), abs(float(extent[1]))))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_tag", default="final95")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max_examples", type=int, default=20)
    args = parser.parse_args()

    cfg = load_clevr_config(None)
    eval_dir = resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes_by_index = {s["image_index"]: s for s in json.loads(scenes_path.read_text())["scenes"]}

    size_pairs: List[Tuple[str, str]] = []
    mat_pairs: List[Tuple[str, str]] = []
    size_errors: List[dict] = []
    mat_errors: List[dict] = []
    size_sources: Counter = Counter()

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        attr_path = folder / "02_attributes" / "attributes.json"
        geom_path = folder / "03_geometry" / "objects_3d.json"
        if not sg_path.is_file():
            continue
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        attrs_by_id = {}
        if attr_path.is_file():
            attrs_by_id = {a["id"]: a for a in json.loads(attr_path.read_text())["objects"]}
        geom_by_id = {}
        if geom_path.is_file():
            geom_by_id = json.loads(geom_path.read_text()).get("objects", {})

        idx = by_image[image_fn][0]["image_index"]
        gt_objects = scenes_by_index[idx]["objects"]
        pairs = _match_pairs(_pred_centroids(sg), _gt_centroids(gt_objects), 28.0)

        for pnode, gobj in pairs:
            pid = pnode["id"]
            attr = attrs_by_id.get(pid, {})
            geom = geom_by_id.get(pid, {})
            extent = geom.get("extent", pnode.get("extent", [0, 0, 0]))
            mask_meta = {}
            masks_json = folder / "01_masks" / "masks.json"
            if masks_json.is_file():
                for m in json.loads(masks_json.read_text()).get("masks", []):
                    if m["id"] == pid:
                        mask_meta = m
                        break

            mask_area = int(mask_meta.get("mask_area", mask_meta.get("area", 0)))
            _, _, raw = compute_size_score(mask_area, extent)
            pred_size = _node_attr(pnode, "size")
            gt_size = str(gobj.get("size", "unknown")).lower()
            size_pairs.append((gt_size, pred_size))
            src = attr.get("size_source", "unknown")
            size_sources[src] += 1

            if pred_size != gt_size:
                size_errors.append({
                    "image": image_fn,
                    "pred_id": pid,
                    "gt_size": gt_size,
                    "pred_size": pred_size,
                    "size_source": src,
                    "mask_area": mask_area,
                    "extent_3d": extent,
                    "metric_3d_lateral": round(_metric_3d(extent), 4),
                    "raw_mask_score": round(raw, 4),
                    "geometry_reliability": geom.get("geometry_reliability"),
                })

            pred_mat = _node_attr(pnode, "material")
            gt_mat = str(gobj.get("material", "unknown")).lower()
            if pred_mat != "unsupported":
                mat_pairs.append((gt_mat, pred_mat))
                if pred_mat != gt_mat:
                    mat_errors.append({
                        "image": image_fn,
                        "pred_id": pid,
                        "gt_material": gt_mat,
                        "pred_material": pred_mat,
                        "material_source": attr.get("material_prediction", attr.get("material")),
                    })

    size_cm = _confusion(size_pairs)
    mat_cm = _confusion(mat_pairs)
    size_correct = sum(1 for g, p in size_pairs if g == p)
    mat_correct = sum(1 for g, p in mat_pairs if g == p)

    report = {
        "eval_dir": str(eval_dir),
        "size_accuracy": round(size_correct / max(len(size_pairs), 1), 4),
        "material_accuracy": round(mat_correct / max(len(mat_pairs), 1), 4),
        "size_confusion": size_cm,
        "material_confusion": mat_cm,
        "size_sources": dict(size_sources),
        "size_misclassified": size_errors[: args.max_examples],
        "material_misclassified": mat_errors[: args.max_examples],
    }
    out = eval_dir / "attribute_confusion_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("size_misclassified", "material_misclassified")}, indent=2))
    print(f"\nSize source breakdown: {dict(size_sources)}")
    print("\nSize confusion (GT rows → pred cols):")
    for gt in sorted(size_cm.keys()):
        print(f"  {gt}: {size_cm[gt]}")
    print(f"\nSize misclassified (first {min(len(size_errors), args.max_examples)}):")
    for e in size_errors[: args.max_examples]:
        print(f"  {e['image']} {e['pred_id']}: gt={e['gt_size']} pred={e['pred_size']} "
              f"src={e['size_source']} metric3d={e['metric_3d_lateral']} raw={e['raw_mask_score']} area={e['mask_area']}")
    print("\nMaterial confusion:")
    for gt in sorted(mat_cm.keys()):
        print(f"  {gt}: {mat_cm[gt]}")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
