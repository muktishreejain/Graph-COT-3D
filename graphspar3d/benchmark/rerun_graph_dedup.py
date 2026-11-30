"""Re-apply graph-aware dedup and rebuild scene graph from saved pipeline artifacts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from graphspar3d.musep.perception.dedup import GraphAwareDedupConfig, deduplicate_objects

logger = logging.getLogger(__name__)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def apply_graph_dedup_to_folder(
    image_folder: Path,
    cfg: dict,
    *,
    config_dir: Optional[Path] = None,
    skip_scene_graph_viz: bool = True,
) -> dict:
    """
    Load stages 01–03 artifacts, apply dedup, rebuild stage 05 scene graph.

    Returns dedup report dict.
    """
    image_folder = image_folder.resolve()
    geom_path = image_folder / "03_geometry" / "objects_3d.json"
    attr_path = image_folder / "02_attributes" / "attributes.json"
    masks_json_path = image_folder / "01_masks" / "masks.json"
    masks_dir = image_folder / "01_masks"

    if not all(p.is_file() for p in (geom_path, attr_path, masks_json_path)):
        raise FileNotFoundError(f"Missing perception artifacts in {image_folder}")

    lift_data = _load_json(geom_path)
    attr_payload = _load_json(attr_path)
    masks_payload = _load_json(masks_json_path)
    masks_list = masks_payload.get("masks", [])
    img_h, img_w = masks_payload.get("image_size", [320, 480])
    masks_by_id = {m["id"]: m for m in masks_list}

    from graphspar3d.utils.spatial_relations import load_masks_for_objects

    object_masks = load_masks_for_objects(masks_list, masks_dir, (img_h, img_w))
    objects_3d = lift_data.get("objects", {})
    refined = attr_payload.get("objects", [])

    dedup_cfg = cfg.get("dedup", {})
    strategy = str(dedup_cfg.get("strategy", "graph_aware"))
    objects_3d, refined, dedup_report = deduplicate_objects(
        objects_3d,
        refined,
        masks_by_id,
        object_masks,
        strategy=strategy,
        iou_threshold=float(dedup_cfg.get("dedup_iou_threshold", 0.75)),
        centroid_distance=float(dedup_cfg.get("dedup_centroid_distance", 0.10)),
        attribute_match_weight=float(dedup_cfg.get("dedup_attribute_match_weight", 0.25)),
        containment_threshold=float(dedup_cfg.get("dedup_containment_threshold", 0.85)),
        depth_distance=float(dedup_cfg.get("dedup_depth_distance", 0.06)),
        graph_iou_threshold=float(dedup_cfg.get("graph_dedup_iou_threshold", 0.45)),
    )

    lift_data["objects"] = objects_3d
    geom_path.write_text(json.dumps(lift_data, indent=2), encoding="utf-8")
    attr_payload["objects"] = refined
    attr_path.write_text(json.dumps(attr_payload, indent=2), encoding="utf-8")

    removed = set(dedup_report.get("removed_duplicates", []))
    if removed:
        masks_list = [m for m in masks_list if m["id"] not in removed]
        masks_payload["masks"] = masks_list
        masks_json_path.write_text(json.dumps(masks_payload, indent=2), encoding="utf-8")
        object_masks = {k: v for k, v in object_masks.items() if k not in removed}

    registry_dir = image_folder / "04_object_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    (registry_dir / "dedup_report.json").write_text(json.dumps(dedup_report, indent=2), encoding="utf-8")

    image_path = image_folder / "image.png"
    if not image_path.is_file():
        geom_image = lift_data.get("image_path")
        if geom_image:
            image_path = Path(geom_image)

    from graphspar3d.pipeline_io.config import load_merged_config
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph

    merged = load_merged_config(config_dir) if config_dir else cfg
    sg_cfg = merged.get("scene_graph", {})
    sg_dir = image_folder / "05_scene_graph"
    sg_dir.mkdir(parents=True, exist_ok=True)

    stage05 = Stage05SceneGraph(**{k: v for k, v in sg_cfg.items() if k != "enabled"})
    attr_by_id = {a["id"]: a for a in refined}
    G = stage05.run_inference(objects_3d, masks_dir, object_attributes=attr_by_id)
    sg_path = stage05.save_outputs(
        G, sg_dir, str(image_path), skip_png=skip_scene_graph_viz,
    )
    if sg_path.is_file():
        root_sg = image_folder / "scene_graph.json"
        root_sg.write_text(sg_path.read_text(encoding="utf-8"), encoding="utf-8")

    dedup_report["scene_graph_path"] = str(sg_path)
    dedup_report["image_folder"] = str(image_folder)
    return dedup_report
