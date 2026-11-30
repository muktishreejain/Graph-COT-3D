#!/usr/bin/env python3
"""Analyze phantom filter removals vs GT/oracle labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.extra_node_analysis import collect_extra_nodes
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, reject_harmful_phantoms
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
    extra_ids = {(e.image_filename, e.object_id): e.category for e in extras}
    pf_cfg = PhantomFilterConfig()

    counts = {"harmful_only": 0, "useful_only": 0, "mixed": 0, "neutral_extra": 0, "gt_matched": 0, "other": 0}
    gt_feats, harm_feats = [], []
    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        geom_path = folder / "03_geometry/objects_3d.json"
        if not geom_path.is_file():
            continue
        geom = json.loads(geom_path.read_text())
        masks = json.loads((folder / "01_masks/masks.json").read_text())
        masks_list = masks["masks"]
        img_h, img_w = masks["image_size"]
        om = load_masks_for_objects(masks_list, folder / "01_masks", (img_h, img_w))
        masks_by_id = {m["id"]: m for m in masks_list}
        attrs = json.loads((folder / "02_attributes/attributes.json").read_text())["objects"]
        _, _, rep = reject_harmful_phantoms(
            geom["objects"], attrs, masks_by_id, om, image_size=(img_h, img_w), cfg=pf_cfg,
        )
        for oid in rep.get("removed_ids", []):
            key = (image_fn, oid)
            detail = next((d for d in rep.get("removed_objects", []) if d["id"] == oid), {})
            obj3d = geom["objects"].get(oid, {})
            row = {
                **detail,
                "geometry_reliability": obj3d.get("geometry_reliability"),
                "depth_std": obj3d.get("depth_std"),
            }
            if key not in extra_ids:
                counts["gt_matched"] += 1
                gt_feats.append(row)
                continue
            ph = oracle.get(key)
            if ph is None:
                counts["other"] += 1
            elif ph["harmful"] and not ph["useful"]:
                counts["harmful_only"] += 1
                harm_feats.append(row)
            elif ph["useful"] and not ph["harmful"]:
                counts["useful_only"] += 1
            elif ph["harmful"] and ph["useful"]:
                counts["mixed"] += 1
            else:
                counts["neutral_extra"] += 1

    print("Removed node breakdown (108 expected):")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    print(f"  total: {sum(counts.values())}")

    import numpy as np
    for label, rows in [("gt_matched_removed", gt_feats), ("harmful_removed", harm_feats)]:
        if not rows:
            continue
        print(f"\n{label} ({len(rows)}):")
        for k in ["area_frac", "compactness", "bbox_coverage", "sam_score", "geometry_reliability", "depth_std"]:
            vals = [r.get(k) for r in rows if r.get(k) is not None]
            if vals:
                print(f"  {k}: mean={np.mean(vals):.4f} p25={np.percentile(vals,25):.4f} p75={np.percentile(vals,75):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
