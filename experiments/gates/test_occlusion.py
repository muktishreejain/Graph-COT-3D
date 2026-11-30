"""
test_occlusion.py — Occlusion validation for Phase-1 outputs.

Usage:
    python experiments/gates/test_occlusion.py --run_dir outputs/run_xxx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def _find_run_paths(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    seg = run_dir / "01_masks"
    if not (seg / "masks.json").exists():
        seg = run_dir / "02_segmentation"
    geom = run_dir / "03_geometry"
    if not (geom / "objects_3d.json").exists():
        geom = run_dir / "03_geometry_lifting" if (run_dir / "03_geometry_lifting").exists() else run_dir / "05_object_lifting"
    sg = run_dir / "05_scene_graph"
    if not (sg / "scene_graph.json").exists():
        sg = run_dir / "04_scene_graph" if (run_dir / "04_scene_graph").exists() else run_dir / "06_scene_graph"
    return {"seg": seg, "geom": geom, "sg": sg, "run": run_dir}


def compute_occlusion_report(run_dir: Path) -> dict:
    from graphspar3d.utils.spatial_relations import load_masks_for_objects, mask_occlusion_score
    from PIL import Image, ImageDraw

    paths = _find_run_paths(run_dir)
    with open(paths["seg"] / "masks.json") as f:
        masks_data = json.load(f)
    with open(paths["geom"] / "objects_3d.json") as f:
        objects_3d = json.load(f)["objects"]
    sg_path = paths["sg"] / "scene_graph.json"
    scene_graph = json.load(open(sg_path)) if sg_path.exists() else {"edges": []}

    image_size = tuple(masks_data.get("image_size", [320, 480]))
    masks = load_masks_for_objects(masks_data["masks"], paths["seg"], image_size)

    per_object = []
    for oid, obj in objects_3d.items():
        vis = float(obj.get("visibility_estimate", 1.0))
        per_object.append({
            "id": oid,
            "visibility": round(vis, 4),
            "occlusion": round(max(0.0, 1.0 - vis), 4),
        })

    per_relation = []
    obj_ids = list(objects_3d.keys())
    for i, a_id in enumerate(obj_ids):
        for b_id in obj_ids[i + 1:]:
            if a_id not in masks or b_id not in masks:
                continue
            da = objects_3d[a_id]["centroid"][2]
            db = objects_3d[b_id]["centroid"][2]
            occ_ab = mask_occlusion_score(masks[a_id], masks[b_id], da, db)
            occ_ba = mask_occlusion_score(masks[b_id], masks[a_id], db, da)
            if occ_ab > 0.05:
                per_relation.append({
                    "source": a_id,
                    "target": b_id,
                    "relation": "occluded_by",
                    "occlusion_score": round(occ_ab, 4),
                    "overlap_ratio": round(float((masks[a_id] & masks[b_id]).sum() / max(masks[a_id].sum(), 1)), 4),
                })
            if occ_ba > 0.05:
                per_relation.append({
                    "source": b_id,
                    "target": a_id,
                    "relation": "occluded_by",
                    "occlusion_score": round(occ_ba, 4),
                    "overlap_ratio": round(float((masks[a_id] & masks[b_id]).sum() / max(masks[b_id].sum(), 1)), 4),
                })

    # Also pull occlusion from scene graph edges
    sg_occlusion = [
        e for e in scene_graph.get("edges", [])
        if e.get("features", {}).get("occlusion_score", 0) > 0
    ]

    report = {
        "run_dir": str(run_dir),
        "per_object": per_object,
        "per_relation": per_relation,
        "scene_graph_occlusion_edges": len(sg_occlusion),
        "num_objects": len(per_object),
        "num_occlusion_relations": len(per_relation),
    }
    return report, masks_data, objects_3d, paths


def render_occlusion_overlay(
    run_dir: Path,
    masks_data: dict,
    objects_3d: dict,
    paths: dict,
    output_path: Path,
) -> None:
    from graphspar3d.utils.spatial_relations import load_masks_for_objects
    from PIL import Image, ImageDraw

    image_path = Path(masks_data.get("image_path", run_dir.parent.parent / "data" / "test.png"))
    if not image_path.exists():
        return
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    h, w = tuple(masks_data.get("image_size", [320, 480]))
    masks = load_masks_for_objects(masks_data["masks"], paths["seg"], (h, w))

    overlay = np.array(img).astype(float)
    for oid, mask in masks.items():
        occ = max(0.0, 1.0 - float(objects_3d.get(oid, {}).get("visibility_estimate", 1.0)))
        color = np.array([255 * occ, 50, 50])
        for ch in range(3):
            overlay[:, :, ch][mask] = overlay[:, :, ch][mask] * 0.5 + color[ch] * 0.5 * occ
    Image.fromarray(overlay.astype(np.uint8)).save(output_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    args = p.parse_args()
    run_dir = Path(args.run_dir)

    report, masks_data, objects_3d, paths = compute_occlusion_report(run_dir)
    out_json = run_dir / "occlusion_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    overlay_path = run_dir / "occlusion_overlay.png"
    try:
        render_occlusion_overlay(run_dir, masks_data, objects_3d, paths, overlay_path)
    except Exception as exc:
        print(f"Overlay skipped: {exc}")

    print(json.dumps({
        "occlusion_report": str(out_json),
        "occlusion_overlay": str(overlay_path),
        "num_occlusion_relations": report["num_occlusion_relations"],
    }, indent=2))


if __name__ == "__main__":
    main()
