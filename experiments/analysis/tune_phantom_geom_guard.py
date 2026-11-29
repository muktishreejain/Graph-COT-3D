#!/usr/bin/env python3
"""Grid search phantom rules with geometry_reliability guard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.extra_node_analysis import collect_extra_nodes
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.background_filter import extract_background_features
from graphspar3d.utils.spatial_relations import load_masks_for_objects


def main() -> int:
    oracle = {}
    for ph in json.loads(
        (PROJECT_ROOT / "outputs/background_filter_eval/n500/roadmap_analysis/roadmap_analysis.json").read_text()
    )["phase1_phantom_analysis"]["phantoms"]:
        oracle[(ph["image_filename"], ph["object_id"])] = ph

    cfg = load_clevr_config(PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml")
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    eval_dir = PROJECT_ROOT / "outputs/background_filter_eval/n500"
    extras = collect_extra_nodes(eval_dir, scenes, sorted(by_image.keys()), limit=9999)
    extra_ids = {(e.image_filename, e.object_id) for e in extras}

    rows = []
    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        geom_path = folder / "03_geometry/objects_3d.json"
        if not geom_path.is_file():
            continue
        geom = json.loads(geom_path.read_text())
        masks = json.loads((folder / "01_masks/masks.json").read_text())
        masks_by_id = {m["id"]: m for m in masks["masks"]}
        img_h, img_w = masks["image_size"]
        om = load_masks_for_objects(masks["masks"], folder / "01_masks", (img_h, img_w))
        for oid in geom["objects"]:
            feat = extract_background_features(
                oid, objects_3d=geom["objects"], masks_by_id=masks_by_id,
                object_masks=om, image_area=img_h * img_w, img_h=img_h, img_w=img_w,
            )
            mmeta = masks_by_id.get(oid, {})
            obj3d = geom["objects"].get(oid, {})
            ph = oracle.get((image_fn, oid), {})
            rows.append({
                **feat,
                "sam_score": float(mmeta.get("sam_score", feat.get("geometry_reliability", 0.5))),
                "geometry_reliability": float(obj3d.get("geometry_reliability", 0.5)),
                "is_extra": (image_fn, oid) in extra_ids,
                "harmful_only": bool(ph.get("harmful")) and not bool(ph.get("useful")),
                "gt_matched": (image_fn, oid) not in extra_ids,
                "fixed": int(ph.get("questions_fixed", 0)),
                "broken": int(ph.get("questions_broken", 0)),
            })

    def eval_rule(area, compact, bbox, sam, max_geom):
        matched = [
            r for r in rows
            if r["area_frac"] < area and r["compactness"] < compact
            and r["bbox_coverage"] < bbox and r["sam_score"] < sam
            and r["geometry_reliability"] <= max_geom
        ]
        harm = sum(1 for r in matched if r["harmful_only"])
        gt = sum(1 for r in matched if r["gt_matched"])
        fixed = sum(r["fixed"] for r in matched)
        broken = sum(r["broken"] for r in matched)
        return len(matched), harm, gt, fixed, broken, fixed - broken

    print("geom_max | n harm gt | net")
    for max_geom in [0.86, 0.87, 0.88, 0.89, 0.90]:
        n, h, gt, fx, br, net = eval_rule(0.025, 0.68, 0.035, 0.92, max_geom)
        if n > 0:
            print(f"  {max_geom:.2f} | {n:3d} {h:3d} {gt:2d} | {net:+4d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
