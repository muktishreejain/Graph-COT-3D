"""Apply background filter and rebuild scene graph from saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Set

from graphspar3d.musep.perception.background_filter import BackgroundFilterConfig, reject_background_fragments


def apply_background_filter_to_folder(
    image_folder: Path,
    cfg: dict,
    *,
    config_dir: Optional[Path] = None,
    remove_ids: Optional[Set[str]] = None,
) -> dict:
    image_folder = image_folder.resolve()
    geom_path = image_folder / "03_geometry" / "objects_3d.json"
    attr_path = image_folder / "02_attributes" / "attributes.json"
    masks_json_path = image_folder / "01_masks" / "masks.json"

    lift_data = json.loads(geom_path.read_text(encoding="utf-8"))
    attr_payload = json.loads(attr_path.read_text(encoding="utf-8"))
    masks_payload = json.loads(masks_json_path.read_text(encoding="utf-8"))
    masks_list = masks_payload.get("masks", [])
    img_h, img_w = masks_payload.get("image_size", [320, 480])
    masks_by_id = {m["id"]: m for m in masks_list}

    from graphspar3d.utils.spatial_relations import load_masks_for_objects
    object_masks = load_masks_for_objects(masks_list, image_folder / "01_masks", (img_h, img_w))

    bf_cfg_dict = cfg.get("background_filter", {})
    bf_cfg = BackgroundFilterConfig(
        enabled=bool(bf_cfg_dict.get("enabled", True)),
        min_area_frac=float(bf_cfg_dict.get("min_area_frac", 0.22)),
        max_geometry_reliability=float(bf_cfg_dict.get("max_geometry_reliability", 0.40)),
        min_depth_std=float(bf_cfg_dict.get("min_depth_std", 0.06)),
        min_bbox_coverage=float(bf_cfg_dict.get("min_bbox_coverage", 0.18)),
        require_floor_contact=bool(bf_cfg_dict.get("require_floor_contact", True)),
        floor_cy_norm_min=float(bf_cfg_dict.get("floor_cy_norm_min", 0.50)),
    )

    objects_3d = lift_data.get("objects", {})
    refined = attr_payload.get("objects", [])

    if remove_ids is not None:
        removed = set(remove_ids)
        report = {
            "enabled": True,
            "nodes_before": len(objects_3d),
            "nodes_after": len(objects_3d) - len(removed & set(objects_3d.keys())),
            "removed_count": len(removed & set(objects_3d.keys())),
            "removed_ids": sorted(removed & set(objects_3d.keys())),
            "mode": "oracle",
        }
        objects_3d = {k: v for k, v in objects_3d.items() if k not in removed}
        refined = [a for a in refined if a["id"] not in removed]
        masks_list = [m for m in masks_list if m["id"] not in removed]
    else:
        objects_3d, refined, report = reject_background_fragments(
            objects_3d, refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=bf_cfg,
        )
        removed = set(report.get("removed_ids", []))
        if removed:
            masks_list = [m for m in masks_list if m["id"] not in removed]

    lift_data["objects"] = objects_3d
    geom_path.write_text(json.dumps(lift_data, indent=2), encoding="utf-8")
    attr_payload["objects"] = refined
    attr_path.write_text(json.dumps(attr_payload, indent=2), encoding="utf-8")
    masks_payload["masks"] = masks_list
    masks_json_path.write_text(json.dumps(masks_payload, indent=2), encoding="utf-8")

    registry_dir = image_folder / "04_object_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    (registry_dir / "background_filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    image_path = image_folder / "image.png"
    if not image_path.is_file():
        ip = lift_data.get("image_path")
        if ip:
            image_path = Path(ip)

    from graphspar3d.pipeline_io.config import load_merged_config
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph

    merged = load_merged_config(config_dir) if config_dir else cfg
    sg_cfg = merged.get("scene_graph", {})
    sg_dir = image_folder / "05_scene_graph"
    sg_dir.mkdir(parents=True, exist_ok=True)

    stage05 = Stage05SceneGraph(**{k: v for k, v in sg_cfg.items() if k != "enabled"})
    attr_by_id = {a["id"]: a for a in refined}
    G = stage05.run_inference(objects_3d, image_folder / "01_masks", object_attributes=attr_by_id)
    sg_path = stage05.save_outputs(G, sg_dir, str(image_path), skip_png=True)
    if sg_path.is_file():
        (image_folder / "scene_graph.json").write_text(sg_path.read_text(encoding="utf-8"), encoding="utf-8")

    report["scene_graph_path"] = str(sg_path)
    report["image_folder"] = str(image_folder)
    return report
