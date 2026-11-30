#!/usr/bin/env python3
"""Recompute size labels from saved objects_3d (no full pipeline rerun)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.attribute_eval import compute_attribute_accuracy
from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.size_score import estimate_size_from_3d_extent, lateral_metric_size


def recompute_eval_sizes(eval_dir: Path, size_cfg: dict) -> None:
    for folder in sorted(eval_dir.iterdir()):
        if not folder.is_dir() or not folder.name.startswith("image_"):
            continue
        geom_path = folder / "03_geometry" / "objects_3d.json"
        attr_path = folder / "02_attributes" / "attributes.json"
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not geom_path.is_file() or not attr_path.is_file():
            continue
        geom = json.loads(geom_path.read_text(encoding="utf-8"))["objects"]
        scene_lat = [lateral_metric_size(o.get("extent", [0, 0, 0])) for o in geom.values()]
        attr_payload = json.loads(attr_path.read_text(encoding="utf-8"))
        for a in attr_payload["objects"]:
            oid = a["id"]
            ext = geom.get(oid, {}).get("extent", [0, 0, 0])
            size, conf = estimate_size_from_3d_extent(
                ext, scene_lat,
                size_boundary=size_cfg.get("size_boundary"),
                size_reference_median=size_cfg.get("size_reference_median"),
                cluster_mode=str(size_cfg.get("cluster_mode", "hybrid")),
                scene_median_ratio=float(size_cfg.get("scene_median_ratio", 0.75)),
                min_cluster_gap=float(size_cfg.get("min_cluster_gap", 0.35)),
            )
            a["size"] = size
            a["size_prediction"] = size
            a["size_confidence"] = conf
            a["size_source"] = "metric_3d_lateral"
            a["size_lateral_metric"] = lateral_metric_size(ext)
            color = a.get("color", "unknown")
            shape = a.get("shape", "cube")
            a["object_name"] = f"{size} {color} {shape}"
        attr_path.write_text(json.dumps(attr_payload, indent=2), encoding="utf-8")
        if sg_path.is_file():
            sg = json.loads(sg_path.read_text(encoding="utf-8"))
            by_id = {a["id"]: a for a in attr_payload["objects"]}
            for n in sg.get("nodes", []):
                ba = by_id.get(n["id"])
                if ba:
                    n["size"] = ba["size"]
                    n["label"] = ba["object_name"]
            sg_path.write_text(json.dumps(sg, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_tag", default="final95")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()
    cfg = load_clevr_config(None)
    size_cfg = cfg.get("size_estimation", {})
    eval_dir = resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)
    recompute_eval_sizes(eval_dir, size_cfg)
    report = compute_attribute_accuracy(eval_dir, args.dataset, args.split, cfg)
    (eval_dir / "attribute_eval_recomputed.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_image"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
