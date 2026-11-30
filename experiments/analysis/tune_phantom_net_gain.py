#!/usr/bin/env python3
"""Counterfactual net-question gain for phantom filter threshold combos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.background_filter import extract_background_features
from graphspar3d.utils.spatial_relations import load_masks_for_objects


def _phantom_oracle() -> dict:
    p = PROJECT_ROOT / "outputs/background_filter_eval/n500/roadmap_analysis/roadmap_analysis.json"
    out = {}
    for ph in json.loads(p.read_text())["phase1_phantom_analysis"]["phantoms"]:
        key = (ph["image_filename"], ph["object_id"])
        out[key] = {
            "harmful": bool(ph.get("harmful")),
            "useful": bool(ph.get("useful")),
            "fixed": int(ph.get("questions_fixed", 0)),
            "broken": int(ph.get("questions_broken", 0)),
        }
    return out


def main() -> int:
    oracle = _phantom_oracle()
    cfg = load_clevr_config(PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml")
    _, by_image, _ = load_filtered_spatial_questions(
        resolve_spatial_questions_path(cfg), "clevr", "val",
    )
    eval_dir = PROJECT_ROOT / "outputs/background_filter_eval/n500"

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
            feat["sam_score"] = float(mmeta.get("sam_score", feat.get("geometry_reliability", 0.5)))
            o = oracle.get((image_fn, oid), {"harmful": False, "useful": False, "fixed": 0, "broken": 0})
            rows.append({**feat, **o, "image": image_fn, "oid": oid})

    def score(area, compact, bbox, sam=None):
        matched = [
            r for r in rows
            if r["area_frac"] < area and r["compactness"] < compact and r["bbox_coverage"] < bbox
            and (sam is None or r["sam_score"] < sam)
        ]
        fixed = sum(r["fixed"] for r in matched)
        broken = sum(r["broken"] for r in matched)
        harm = sum(1 for r in matched if r["harmful"] and not r["useful"])
        usef = sum(1 for r in matched if r["useful"] and not r["harmful"])
        return len(matched), harm, usef, fixed, broken, fixed - broken

    print(f"total nodes: {len(rows)}")
    print("area  compact bbox  sam   | n harm use | fixed broken net")
    for area in [0.015, 0.02, 0.025]:
        for compact in [0.68, 0.70]:
            for bbox in [0.025, 0.03, 0.035, 0.04]:
                for sam in [None, 0.91, 0.92]:
                    n, h, u, fx, br, net = score(area, compact, bbox, sam)
                    if n >= 20 and net > 0:
                        sam_s = "none" if sam is None else f"{sam:.2f}"
                        print(
                            f"{area:.3f} {compact:.2f} {bbox:.3f} {sam_s:>4} | "
                            f"{n:3d} {h:3d} {u:3d} | {fx:4d} {br:4d} {net:+4d}"
                        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
