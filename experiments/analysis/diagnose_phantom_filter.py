#!/usr/bin/env python3
"""Diagnose phantom filter match rate on known full-object FPs."""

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
from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, estimate_neighbor_count, is_harmful_phantom
from graphspar3d.utils.spatial_relations import load_masks_for_objects


def main() -> int:
    cfg = load_clevr_config(PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    spatial = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial, "clevr", "val")
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    eval_dir = PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500"
    extras = collect_extra_nodes(eval_dir, scenes, sorted(by_image.keys()), limit=9999)
    fps = [e for e in extras if e.category == "full_object_false_positive"]
    print(f"full_object_fps: {len(fps)}")

    cfg_pf = PhantomFilterConfig()
    feats = []
    for e in fps:
        folder = eval_dir / image_folder_name(e.image_filename)
        geom = json.loads((folder / "03_geometry" / "objects_3d.json").read_text())
        masks = json.loads((folder / "01_masks" / "masks.json").read_text())
        masks_by_id = {m["id"]: m for m in masks["masks"]}
        img_h, img_w = masks["image_size"]
        om = load_masks_for_objects(masks["masks"], folder / "01_masks", (img_h, img_w))
        feat = extract_background_features(
            e.object_id,
            objects_3d=geom["objects"],
            masks_by_id=masks_by_id,
            object_masks=om,
            image_area=img_h * img_w,
            img_h=img_h,
            img_w=img_w,
        )
        nb = estimate_neighbor_count(
            e.object_id, geom["objects"], masks_by_id,
            neighbor_dist_px=cfg_pf.neighbor_dist_px,
        )
        ok, _ = is_harmful_phantom(feat, neighbor_count=nb, cfg=cfg_pf)
        feats.append((feat.get("area_frac", 0), feat.get("compactness", 0), nb, ok))

    arr = np.array(feats)
    print(f"current rule matches: {int(arr[:, 3].sum())} / {len(feats)}")
    print(f"area_frac  mean={arr[:, 0].mean():.4f} p90={np.percentile(arr[:, 0], 90):.4f}")
    print(f"compactness mean={arr[:, 1].mean():.4f} p90={np.percentile(arr[:, 1], 90):.4f}")
    print(f"neighbors  mean={arr[:, 2].mean():.1f} p90={np.percentile(arr[:, 2], 90):.1f}")

    for area in [0.025, 0.03, 0.035, 0.04]:
        for compact in [0.75, 0.80, 0.85]:
            for nb_min in [2, 3]:
                m = sum(1 for a, c, n, _ in feats if a < area and c < compact and n >= nb_min)
                if m > 0:
                    print(f"  area<{area} compact<{compact} nb>={nb_min}: {m}")

    # scan all nodes in eval for phantom filter removals
    total_match = 0
    total_nodes = 0
    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        geom_path = folder / "03_geometry" / "objects_3d.json"
        if not geom_path.is_file():
            continue
        geom = json.loads(geom_path.read_text())
        masks = json.loads((folder / "01_masks" / "masks.json").read_text())
        masks_by_id = {m["id"]: m for m in masks["masks"]}
        img_h, img_w = masks["image_size"]
        om = load_masks_for_objects(masks["masks"], folder / "01_masks", (img_h, img_w))
        for oid in geom["objects"]:
            total_nodes += 1
            feat = extract_background_features(
                oid, objects_3d=geom["objects"], masks_by_id=masks_by_id,
                object_masks=om, image_area=img_h * img_w, img_h=img_h, img_w=img_w,
            )
            nb = estimate_neighbor_count(oid, geom["objects"], masks_by_id, neighbor_dist_px=55)
            ok, _ = is_harmful_phantom(feat, neighbor_count=nb, cfg=cfg_pf)
            if ok:
                total_match += 1
    print(f"all nodes matching current rule: {total_match} / {total_nodes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
