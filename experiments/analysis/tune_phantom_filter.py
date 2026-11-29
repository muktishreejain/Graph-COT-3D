#!/usr/bin/env python3
"""Tune phantom filter thresholds against oracle harmful-only labels."""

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
from graphspar3d.musep.perception.phantom_filter import estimate_neighbor_count
from graphspar3d.utils.spatial_relations import load_masks_for_objects


def _oracle_harmful() -> dict:
    p = PROJECT_ROOT / "outputs/background_filter_eval/n500/roadmap_analysis/roadmap_analysis.json"
    out = {}
    for ph in json.loads(p.read_text()).get("phase1_phantom_analysis", {}).get("phantoms", []):
        if ph.get("harmful") and not ph.get("useful"):
            out[(ph["image_filename"], ph["object_id"])] = True
    return out


def main() -> int:
    oracle = _oracle_harmful()
    cfg = load_clevr_config(PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml")
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    eval_dir = PROJECT_ROOT / "outputs/background_filter_eval/n500"
    extras = [
        e for e in collect_extra_nodes(eval_dir, scenes, sorted(by_image.keys()), limit=9999)
        if e.category == "full_object_false_positive"
    ]

    rows = []
    for e in extras:
        folder = eval_dir / image_folder_name(e.image_filename)
        geom = json.loads((folder / "03_geometry/objects_3d.json").read_text())
        masks = json.loads((folder / "01_masks/masks.json").read_text())
        masks_by_id = {m["id"]: m for m in masks["masks"]}
        img_h, img_w = masks["image_size"]
        om = load_masks_for_objects(masks["masks"], folder / "01_masks", (img_h, img_w))
        feat = extract_background_features(
            e.object_id, objects_3d=geom["objects"], masks_by_id=masks_by_id,
            object_masks=om, image_area=img_h * img_w, img_h=img_h, img_w=img_w,
        )
        nb150 = estimate_neighbor_count(e.object_id, geom["objects"], masks_by_id, neighbor_dist_px=150.0)
        sam = float(masks_by_id.get(e.object_id, {}).get("sam_score", feat.get("geometry_reliability", 0.5)))
        rows.append({
            **feat,
            "sam_score": sam,
            "harmful": oracle.get((e.image_filename, e.object_id), False),
            "nb150": nb150,
        })

    harm = [r for r in rows if r["harmful"]]
    print(f"harmful-only oracle: {len(harm)} / {len(rows)}")

    print("\nNeighbor counts at 150px:")
    for label, subset in [("harmful", harm), ("other", [r for r in rows if not r["harmful"]])]:
        if subset:
            v = [r["nb150"] for r in subset]
            print(f"  {label}: mean={np.mean(v):.2f} p50={np.median(v):.0f}")

    print("\nGrid (area, compactness) — harmful recall / useful FP on extras:")
    for area in [0.035, 0.04, 0.045, 0.05]:
        for compact in [0.72, 0.75, 0.78, 0.80]:
            tp = sum(1 for r in harm if r["area_frac"] < area and r["compactness"] < compact)
            fp = sum(1 for r in rows if not r["harmful"] and r["area_frac"] < area and r["compactness"] < compact)
            print(f"  area<{area:.3f} compact<{compact:.2f}: recall={tp}/{len(harm)} fp_extras={fp}")

    # Roadmap oracle feature stats
    roadmap = json.loads(
        (PROJECT_ROOT / "outputs/background_filter_eval/n500/roadmap_analysis/roadmap_analysis.json").read_text()
    )
    phs = roadmap["phase1_phantom_analysis"]["phantoms"]
    for label, pred in [
        ("harmful_only", lambda x: x["harmful"] and not x["useful"]),
        ("useful_only", lambda x: x["useful"] and not x["harmful"]),
    ]:
        sub = [x for x in phs if pred(x)]
        print(f"\nRoadmap {label}: {len(sub)}")
        for k in ["area_frac", "compactness", "sam_score", "geometry_reliability", "depth_std", "bbox_coverage"]:
            vals = [x["features"].get(k) for x in sub if x["features"].get(k) is not None]
            if vals:
                print(
                    f"  {k}: mean={np.mean(vals):.4f} "
                    f"p25={np.percentile(vals, 25):.4f} p75={np.percentile(vals, 75):.4f}"
                )

    print("\nGrid with bbox_coverage + area + compact:")
    for area in [0.015, 0.02, 0.025, 0.03]:
        for compact in [0.68, 0.70, 0.72]:
            for bbox in [0.03, 0.04, 0.05]:
                tp = sum(
                    1 for r in harm
                    if r["area_frac"] < area and r["compactness"] < compact
                    and r.get("bbox_coverage", 1) < bbox
                )
                fp = sum(
                    1 for r in rows
                    if not r["harmful"] and r["area_frac"] < area
                    and r["compactness"] < compact and r.get("bbox_coverage", 1) < bbox
                )
                if tp >= 15:
                    print(f"  area<{area} c<{compact} bbox<{bbox}: recall={tp}/{len(harm)} fp={fp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
