#!/usr/bin/env python3
"""Re-apply perception + rebuild scene graphs on saved eval artifacts, then re-grade."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.image_runner import answer_questions, enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.report import aggregate_summary, build_result_records, save_outputs
from graphspar3d.benchmark.rerun_post_perception_filters import apply_post_perception_filters_to_folder
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.musep.perception.apply import apply_perception_refinement, resolve_classifier_inputs
from graphspar3d.pipeline_io.config import load_merged_config, load_perception_config

logger = logging.getLogger(__name__)


def _refresh_stage02(folder: Path, device: str) -> None:
    from graphspar3d.psg3d.uncertainty.pipeline.stage02_attributes import Stage02Attributes
    from graphspar3d.pipeline_io.output_manager import OutputManager
    from graphspar3d.utils.checkpoint_paths import resolve_dinov2_dir, resolve_shape_classifier

    mgr = OutputManager(folder)
    masks_payload = json.loads((folder / "01_masks" / "masks.json").read_text(encoding="utf-8"))
    image_path = Path(masks_payload.get("image_path") or (folder / "image.png"))
    if not image_path.is_file():
        attr_path = mgr.attributes_json
        if attr_path.is_file():
            image_path = Path(json.loads(attr_path.read_text(encoding="utf-8")).get("image_path", image_path))
    if not image_path.is_file():
        return
    Stage02Attributes(
        dinov2_path=str(resolve_dinov2_dir()),
        shape_checkpoint=resolve_shape_classifier(),
        device=device,
        debug_dir=mgr.attributes_dir,
        crop_mode="scene_bbox",
    ).run(out=mgr, image_path=image_path)


def _reapply_perception(folder: Path, config_dir: Path) -> None:
    attrs_path = folder / "02_attributes" / "attributes.json"
    shape_debug_path = folder / "02_attributes" / "shape_debug.json"
    geom_path = folder / "03_geometry" / "objects_3d.json"
    masks_path = folder / "01_masks" / "masks.json"
    point_path = folder / "03_geometry" / "point_map.npz"

    if not all(p.is_file() for p in (attrs_path, shape_debug_path, geom_path, masks_path, point_path)):
        return

    attrs = json.loads(attrs_path.read_text(encoding="utf-8"))
    shape_debug = json.loads(shape_debug_path.read_text(encoding="utf-8"))
    objects_3d = json.loads(geom_path.read_text(encoding="utf-8"))["objects"]
    masks = json.loads(masks_path.read_text(encoding="utf-8"))
    masks_by_id = {m["id"]: m for m in masks["masks"]}
    img_h, img_w = masks["image_size"]

    debug_by_id = {o["id"]: o for o in shape_debug.get("objects", [])}
    pre_attrs = [
        resolve_classifier_inputs(a, shape_debug_by_id=debug_by_id, masks_by_id=masks_by_id)
        for a in attrs["objects"]
    ]

    cfg = load_merged_config(config_dir)
    perception_cfg = load_perception_config(cfg).__dict__
    point_map = np.load(point_path)["point_map"]

    refined, _ = apply_perception_refinement(
        pre_attrs,
        objects_3d,
        masks_by_id,
        point_map,
        (img_h, img_w),
        folder / "01_masks",
        perception_cfg,
    )
    attrs["objects"] = refined
    attrs_path.write_text(json.dumps(attrs, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--refresh_stage02", action="store_true",
                        help="Re-run DINOv2 classifier on saved masks before perception repair")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg = load_clevr_config(args.config)
    config_dir = PROJECT_ROOT / "configs"
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    eval_dir = args.eval_dir.resolve()

    images = sorted(by_image.keys())[:500]
    if args.limit > 0:
        images = images[: args.limit]

    processed = 0
    for fn in images:
        folder = eval_dir / image_folder_name(fn)
        if not folder.is_dir():
            continue
        if args.refresh_stage02:
            _refresh_stage02(folder, args.device)
        _reapply_perception(folder, config_dir)
        apply_post_perception_filters_to_folder(folder, cfg, config_dir=config_dir)
        processed += 1
        if processed % 50 == 0:
            logger.info("Repaired %d images", processed)

    all_rows = []
    for fn in images:
        folder = eval_dir / image_folder_name(fn)
        sg = folder / "05_scene_graph" / "scene_graph.json"
        if not sg.is_file():
            sg = folder / "scene_graph.json"
        if not sg.is_file():
            continue
        graph = enrich_graph(json.loads(sg.read_text(encoding="utf-8")), probabilistic=False)
        qs = by_image.get(fn, [])
        preds = answer_questions(graph, qs, log_questions=False)
        for p, q in zip(preds, qs):
            p["ground_truth"] = q.get("answer")
            p["correct"] = answers_match(p.get("prediction", ""), str(q.get("answer", "")))
        all_rows.extend(build_result_records(folder.name, str(folder / "image.png"), preds, has_ground_truth=True))

    summary = aggregate_summary(all_rows)
    save_outputs(eval_dir, all_rows, summary, dataset="clevr", split="val", ablation_tag="repaired")
    (eval_dir / "repair_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({
        "images_repaired": processed,
        "accuracy": summary.get("accuracy"),
        "correct": summary.get("correct"),
        "total": summary.get("total"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
