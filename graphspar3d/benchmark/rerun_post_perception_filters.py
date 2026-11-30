"""Apply background + phantom filters and rebuild scene graph on saved eval artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Set

from graphspar3d.musep.perception.background_filter import BackgroundFilterConfig, reject_background_fragments
from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, reject_harmful_phantoms
from graphspar3d.benchmark.analysis.mask_association_strategies import apply_association_bboxes


def apply_post_perception_filters_to_folder(
    image_folder: Path,
    cfg: dict,
    *,
    config_dir: Optional[Path] = None,
    remove_ids: Optional[Set[str]] = None,
) -> dict:
    """Background filter + phantom filter + scene graph rebuild."""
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

    objects_3d = lift_data.get("objects", {})
    objects_3d = apply_association_bboxes(objects_3d, object_masks, masks_by_id)
    refined = attr_payload.get("objects", [])
    reports = {}

    if remove_ids is not None:
        removed = set(remove_ids)
        objects_3d = {k: v for k, v in objects_3d.items() if k not in removed}
        refined = [a for a in refined if a["id"] not in removed]
        masks_list = [m for m in masks_list if m["id"] not in removed]
        reports["oracle"] = {"removed_ids": sorted(removed)}
    else:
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
        objects_3d, refined, bg_report = reject_background_fragments(
            objects_3d, refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=bf_cfg,
        )
        reports["background_filter"] = bg_report
        removed_bg = set(bg_report.get("removed_ids", []))
        if removed_bg:
            masks_list = [m for m in masks_list if m["id"] not in removed_bg]
            object_masks = {k: v for k, v in object_masks.items() if k not in removed_bg}
            masks_by_id = {m["id"]: m for m in masks_list}

        pf_cfg_dict = cfg.get("phantom_filter", {})
        pf_cfg = PhantomFilterConfig(
            enabled=bool(pf_cfg_dict.get("enabled", True)),
            max_area_frac=float(pf_cfg_dict.get("max_area_frac", 0.025)),
            max_compactness=float(pf_cfg_dict.get("max_compactness", 0.68)),
            max_bbox_coverage=float(pf_cfg_dict.get("max_bbox_coverage", 0.035)),
            max_sam_score=float(pf_cfg_dict.get("max_sam_score", 0.92)),
            max_geometry_reliability=float(pf_cfg_dict.get("max_geometry_reliability", 0.87)),
            min_neighbor_count=int(pf_cfg_dict.get("min_neighbor_count", 0)),
            neighbor_dist_px=float(pf_cfg_dict.get("neighbor_dist_px", 150.0)),
        )
        objects_3d, refined, pf_report = reject_harmful_phantoms(
            objects_3d, refined, masks_by_id, object_masks,
            image_size=(img_h, img_w), cfg=pf_cfg,
        )
        reports["phantom_filter"] = pf_report
        removed_pf = set(pf_report.get("removed_ids", []))
        if removed_pf:
            masks_list = [m for m in masks_list if m["id"] not in removed_pf]

    lift_data["objects"] = objects_3d
    geom_path.write_text(json.dumps(lift_data, indent=2), encoding="utf-8")
    attr_payload["objects"] = refined
    attr_path.write_text(json.dumps(attr_payload, indent=2), encoding="utf-8")
    masks_payload["masks"] = masks_list
    masks_json_path.write_text(json.dumps(masks_payload, indent=2), encoding="utf-8")

    from graphspar3d.psg3d.graph.node_identity import remap_shape_debug, renumber_pipeline_objects
    objects_3d, refined, masks_list, id_map = renumber_pipeline_objects(
        objects_3d, refined, masks_list,
    )
    if id_map:
        reports["node_renumber"] = {"id_map": id_map, "strategy": "stable_id"}
        shape_debug_path = image_folder / "02_attributes" / "shape_debug.json"
        if shape_debug_path.is_file():
            sd = json.loads(shape_debug_path.read_text(encoding="utf-8"))
            sd = remap_shape_debug(sd, id_map)
            shape_debug_path.write_text(json.dumps(sd, indent=2), encoding="utf-8")
        lift_data["objects"] = objects_3d
        geom_path.write_text(json.dumps(lift_data, indent=2), encoding="utf-8")
        attr_payload["objects"] = refined
        attr_path.write_text(json.dumps(attr_payload, indent=2), encoding="utf-8")
        masks_payload["masks"] = masks_list
        masks_json_path.write_text(json.dumps(masks_payload, indent=2), encoding="utf-8")
        object_masks = load_masks_for_objects(masks_list, image_folder / "01_masks", (img_h, img_w))
        masks_by_id = {m["id"]: m for m in masks_list}

    registry_dir = image_folder / "04_object_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    (registry_dir / "post_perception_filter_report.json").write_text(
        json.dumps(reports, indent=2), encoding="utf-8",
    )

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

    reports["nodes_after"] = len(objects_3d)
    reports["scene_graph_path"] = str(sg_path)
    reports["image_folder"] = str(image_folder)
    return reports
