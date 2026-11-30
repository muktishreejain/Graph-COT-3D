#!/usr/bin/env python3
"""Scan eval artifacts for near-miss duplicate pairs (per gate)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.musep.perception.dedup import GraphAwareDedupConfig, _mask_iou, _containment_ratio, _centroid_dist, _depth_z, _attr_color, _attr_shape
from graphspar3d.utils.spatial_relations import load_masks_for_objects


def scan_folder(folder: Path, cfg: GraphAwareDedupConfig) -> dict:
    geom = json.loads((folder / "03_geometry" / "objects_3d.json").read_text())["objects"]
    attrs = {a["id"]: a for a in json.loads((folder / "02_attributes" / "attributes.json").read_text())["objects"]}
    masks_j = json.loads((folder / "01_masks" / "masks.json").read_text())
    masks = load_masks_for_objects(masks_j["masks"], folder / "01_masks", tuple(masks_j["image_size"]))
    ids = list(geom.keys())
    stats = {
        "nodes": len(ids),
        "pairs": 0,
        "pass_color_shape": 0,
        "pass_centroid": 0,
        "pass_depth": 0,
        "pass_overlap": 0,
        "full_duplicate": 0,
    }
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            stats["pairs"] += 1
            attr_a, attr_b = attrs[a], attrs[b]
            if cfg.require_same_color and _attr_color(attr_a) != _attr_color(attr_b):
                continue
            if cfg.require_same_shape and _attr_shape(attr_a) != _attr_shape(attr_b):
                continue
            stats["pass_color_shape"] += 1
            c_dist = _centroid_dist(geom[a].get("centroid", [0, 0, 0]), geom[b].get("centroid", [0, 0, 0]))
            if c_dist > cfg.centroid_distance:
                continue
            stats["pass_centroid"] += 1
            z_dist = abs(_depth_z(geom[a]) - _depth_z(geom[b]))
            if z_dist > cfg.depth_distance:
                continue
            stats["pass_depth"] += 1
            ma, mb = masks.get(a), masks.get(b)
            if ma is None or mb is None:
                continue
            iou = _mask_iou(ma, mb)
            contain = max(_containment_ratio(ma, mb), _containment_ratio(mb, ma))
            if iou >= cfg.iou_threshold or contain >= cfg.containment_threshold:
                stats["pass_overlap"] += 1
                stats["full_duplicate"] += 1
    return stats


def main() -> int:
    eval_dir = PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full"
    cfg = GraphAwareDedupConfig()
    totals = {k: 0 for k in ("nodes", "pairs", "pass_color_shape", "pass_centroid", "pass_depth", "pass_overlap", "full_duplicate")}
    images_with_dup = 0
    n = 0
    for folder in sorted(eval_dir.glob("image_*")):
        if not (folder / "03_geometry" / "objects_3d.json").is_file():
            continue
        s = scan_folder(folder, cfg)
        n += 1
        for k in totals:
            totals[k] += s[k]
        if s["full_duplicate"]:
            images_with_dup += 1
    print(json.dumps({"images": n, "images_with_duplicates": images_with_dup, **totals}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
