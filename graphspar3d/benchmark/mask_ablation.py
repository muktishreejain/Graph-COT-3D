"""Replay mask-processing ablation stages on saved eval artifacts."""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.image_runner import answer_questions
from graphspar3d.benchmark.paper_metrics import load_node_recall_metrics
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.report import aggregate_summary, build_result_records
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.musep.perception.background_filter import BackgroundFilterConfig, reject_background_fragments
from graphspar3d.musep.perception.dedup import deduplicate_objects
from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, reject_harmful_phantoms
from graphspar3d.utils.spatial_relations import load_masks_for_objects

logger = logging.getLogger(__name__)

ABLATION_ROWS = (
    {
        "configuration": "Raw SAM2",
        "slug": "raw_sam2",
        "background_filter": False,
        "phantom_filter": False,
        "dedup": False,
    },
    {
        "configuration": "+ Background Filter",
        "slug": "plus_background_filter",
        "background_filter": True,
        "phantom_filter": False,
        "dedup": False,
    },
    {
        "configuration": "+ Phantom Filter",
        "slug": "plus_phantom_filter",
        "background_filter": True,
        "phantom_filter": True,
        "dedup": False,
    },
    {
        "configuration": "+ Deduplication",
        "slug": "plus_deduplication",
        "background_filter": True,
        "phantom_filter": True,
        "dedup": True,
    },
    {
        "configuration": "Full Pipeline",
        "slug": "full_pipeline",
        "background_filter": True,
        "phantom_filter": True,
        "dedup": True,
        "use_primary_eval": True,
    },
)


@dataclass
class BootstrapState:
    objects_3d: dict
    attributes: List[dict]
    masks: List[dict]
    image_size: Tuple[int, int]


def load_pre_filter_bootstrap(image_folder: Path) -> Optional[BootstrapState]:
    """Load pre-filter object state for ablation replay."""
    image_folder = image_folder.resolve()
    bootstrap_path = image_folder / "04_object_registry" / "pre_filter_bootstrap.json"
    if bootstrap_path.is_file():
        payload = json.loads(bootstrap_path.read_text(encoding="utf-8"))
        masks = payload.get("masks", [])
        size = payload.get("image_size", [320, 480])
        return BootstrapState(
            objects_3d=copy.deepcopy(payload.get("objects_3d", {})),
            attributes=copy.deepcopy(payload.get("attributes", [])),
            masks=copy.deepcopy(masks),
            image_size=(int(size[0]), int(size[1])),
        )

    registry_path = image_folder / "04_object_registry" / "object_registry.json"
    geom_path = image_folder / "03_geometry" / "objects_3d.json"
    attr_path = image_folder / "02_attributes" / "attributes.json"
    masks_path = image_folder / "01_masks" / "masks.json"
    if not all(p.is_file() for p in (registry_path, geom_path, attr_path, masks_path)):
        return None

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    geom = json.loads(geom_path.read_text(encoding="utf-8"))
    attrs = json.loads(attr_path.read_text(encoding="utf-8"))
    masks_payload = json.loads(masks_path.read_text(encoding="utf-8"))
    reg_ids = set(registry.get("objects", {}).keys())
    geom_ids = set(geom.get("objects", {}).keys())
    mask_ids = {m["id"] for m in masks_payload.get("masks", [])}
    if reg_ids and reg_ids == geom_ids == mask_ids:
        size = masks_payload.get("image_size", [320, 480])
        return BootstrapState(
            objects_3d=copy.deepcopy(geom["objects"]),
            attributes=copy.deepcopy(attrs.get("objects", [])),
            masks=copy.deepcopy(masks_payload.get("masks", [])),
            image_size=(int(size[0]), int(size[1])),
        )
    return None


def apply_ablation_filters(
    state: BootstrapState,
    cfg: dict,
    *,
    enable_background: bool,
    enable_phantom: bool,
    enable_dedup: bool,
    masks_dir: Path,
) -> Tuple[dict, List[dict], List[dict], dict]:
    """Apply staged perception filters; return objects_3d, attributes, masks, reports."""
    objects_3d = copy.deepcopy(state.objects_3d)
    refined = copy.deepcopy(state.attributes)
    masks_list = copy.deepcopy(state.masks)
    img_h, img_w = state.image_size
    masks_by_id = {m["id"]: m for m in masks_list}
    object_masks = load_masks_for_objects(masks_list, masks_dir, (img_h, img_w))
    reports: dict = {}

    if enable_background:
        bf_cfg_dict = cfg.get("background_filter", {})
        bf_cfg = BackgroundFilterConfig(
            enabled=True,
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
        removed = set(bg_report.get("removed_ids", []))
        if removed:
            masks_list = [m for m in masks_list if m["id"] not in removed]
            object_masks = {k: v for k, v in object_masks.items() if k not in removed}
            masks_by_id = {m["id"]: m for m in masks_list}

    if enable_phantom:
        pf_cfg_dict = cfg.get("phantom_filter", {})
        pf_cfg = PhantomFilterConfig(
            enabled=True,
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
        removed = set(pf_report.get("removed_ids", []))
        if removed:
            masks_list = [m for m in masks_list if m["id"] not in removed]
            object_masks = {k: v for k, v in object_masks.items() if k not in removed}
            masks_by_id = {m["id"]: m for m in masks_list}

    if enable_dedup:
        dedup_cfg = cfg.get("dedup", {})
        objects_3d, refined, dedup_report = deduplicate_objects(
            objects_3d,
            refined,
            masks_by_id,
            object_masks,
            strategy=str(dedup_cfg.get("strategy", "graph_aware")),
            iou_threshold=float(dedup_cfg.get("dedup_iou_threshold", 0.75)),
            centroid_distance=float(dedup_cfg.get("dedup_centroid_distance", 0.08)),
            attribute_match_weight=float(dedup_cfg.get("dedup_attribute_match_weight", 0.25)),
            containment_threshold=float(dedup_cfg.get("dedup_containment_threshold", 0.85)),
            depth_distance=float(dedup_cfg.get("dedup_depth_distance", 0.06)),
            graph_iou_threshold=float(dedup_cfg.get("graph_dedup_iou_threshold", 0.45)),
        )
        reports["dedup"] = dedup_report
        removed = set(dedup_report.get("removed_duplicates", []))
        if removed:
            masks_list = [m for m in masks_list if m["id"] not in removed]
            object_masks = {k: v for k, v in object_masks.items() if k not in removed}

    from graphspar3d.psg3d.graph.node_identity import renumber_pipeline_objects

    objects_3d, refined, masks_list, id_map = renumber_pipeline_objects(
        objects_3d, refined, masks_list,
    )
    if id_map:
        reports["node_renumber"] = {"id_map": id_map}
        object_masks = load_masks_for_objects(masks_list, masks_dir, (img_h, img_w))

    return objects_3d, refined, masks_list, reports


def build_scene_graph(
    image_folder: Path,
    objects_3d: dict,
    refined: List[dict],
    cfg: dict,
    *,
    config_dir: Optional[Path] = None,
) -> dict:
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph
    from graphspar3d.pipeline_io.config import load_merged_config
    from graphspar3d.psg3d.graph.node_identity import apply_node_harmonization

    merged = load_merged_config(config_dir) if config_dir else cfg
    sg_cfg = merged.get("scene_graph", {})
    stage05 = Stage05SceneGraph(**{k: v for k, v in sg_cfg.items() if k != "enabled"})
    attr_by_id = {a["id"]: a for a in refined}
    graph = stage05.run_inference(
        objects_3d, image_folder / "01_masks", object_attributes=attr_by_id,
    )
    image_path = str(image_folder / "image.png")
    graph_dict = stage05._builder.to_dict(graph, image_path=image_path, graph_image="")
    return apply_node_harmonization(graph_dict)


def replay_ablation_on_image(
    image_folder: Path,
    questions: List[dict],
    cfg: dict,
    row: dict,
    *,
    config_dir: Optional[Path] = None,
    scenes_by_index: Optional[dict] = None,
) -> Tuple[Optional[dict], Optional[str]]:
    """Replay one ablation row on a single image folder; return scene graph + skip reason."""
    if row.get("use_primary_eval"):
        sg_path = image_folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = image_folder / "scene_graph.json"
        if not sg_path.is_file():
            return None, "missing scene graph"
        return json.loads(sg_path.read_text(encoding="utf-8")), None

    bootstrap = load_pre_filter_bootstrap(image_folder)
    if bootstrap is None:
        return None, (
            "missing pre_filter_bootstrap.json and registry/geometry/mask counts disagree "
            "(filters removed objects without a saved bootstrap snapshot)"
        )

    objects_3d, refined, _masks, _reports = apply_ablation_filters(
        bootstrap,
        cfg,
        enable_background=bool(row.get("background_filter")),
        enable_phantom=bool(row.get("phantom_filter")),
        enable_dedup=bool(row.get("dedup")),
        masks_dir=image_folder / "01_masks",
    )
    scene_graph = build_scene_graph(
        image_folder, objects_3d, refined, cfg, config_dir=config_dir,
    )
    return scene_graph, None


def compute_node_recall_for_cached_graphs(
    source_eval_dir: Path,
    sg_cache_dir: Path,
    image_names: List[str],
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
) -> dict:
    """Node recall from cached scene graphs + source-eval masks (no disk copies)."""
    from graphspar3d.benchmark.node_recall import (
        _gt_centroids,
        _match_scene_graph_to_gt,
        _pred_centroids,
    )

    spatial_path = questions_path or resolve_eval_questions_path(
        cfg, eval_dir=source_eval_dir,
    )
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    rows: List[dict] = []
    total_tp = total_fp = total_fn = 0
    for image_fn in image_names:
        if image_fn not in by_image:
            continue
        folder_name = image_folder_name(image_fn)
        sg_src = sg_cache_dir / f"{folder_name}.json"
        if not sg_src.is_file():
            continue
        sg = json.loads(sg_src.read_text(encoding="utf-8"))
        qs = by_image[image_fn]
        idx = qs[0].get("image_index")
        if idx is None or idx not in scenes_by_index:
            continue
        gt_objects = scenes_by_index[idx]["objects"]
        gt_centroids = _gt_centroids(gt_objects)
        src_folder = source_eval_dir / folder_name
        tp, fp, fn, matches = _match_scene_graph_to_gt(
            src_folder, sg, gt_centroids,
        )
        pred_centroids = _pred_centroids(sg)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        pred_n = len(pred_centroids)
        gt_n = len(gt_objects)
        recall = tp / gt_n if gt_n else 0.0
        precision = tp / pred_n if pred_n else 0.0
        duplicate_rate = fp / pred_n if pred_n else 0.0
        rows.append({
            "image_filename": image_fn,
            "image_index": idx,
            "pred_nodes": pred_n,
            "gt_objects": gt_n,
            "delta": pred_n - gt_n,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "object_recall": round(recall, 4),
            "object_precision": round(precision, 4),
            "over_detection": 1.0 if pred_n > gt_n else 0.0,
            "under_detection": 1.0 if pred_n < gt_n else 0.0,
            "duplicate_rate": round(duplicate_rate, 4),
            "matches": matches,
        })

    if not rows:
        return {"num_images": 0, "error": "no cached scene graphs found"}

    n = len(rows)
    agg_recall = total_tp / max(total_tp + total_fn, 1)
    agg_precision = total_tp / max(total_tp + total_fp, 1)
    return {
        "num_images": n,
        "aggregate": {
            "object_recall": round(agg_recall, 4),
            "object_precision": round(agg_precision, 4),
            "over_detection_rate": round(sum(r["over_detection"] for r in rows) / n, 4),
            "under_detection_rate": round(sum(r["under_detection"] for r in rows) / n, 4),
            "duplicate_rate": round(sum(r["duplicate_rate"] for r in rows) / n, 4),
            "mean_abs_count_error": round(sum(abs(r["delta"]) for r in rows) / n, 4),
            "exact_match_rate": round(sum(1 for r in rows if r["delta"] == 0) / n, 4),
        },
        "per_image": rows,
    }


def repair_node_recall(
    source_eval_dir: Path,
    output_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
) -> dict:
    """Recompute node_recall_report.json from existing scene_graphs/ cache."""
    sg_cache_dir = output_dir / "scene_graphs"
    manifest_path = output_dir / "ablation_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        processed = int(manifest.get("processed_images", 0))
    else:
        processed = len(list(sg_cache_dir.glob("image_*.json")))

    spatial_path = resolve_eval_questions_path(cfg, eval_dir=source_eval_dir)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    image_names = sorted(by_image.keys())[:processed] if processed else sorted(by_image.keys())

    node_report = compute_node_recall_for_cached_graphs(
        source_eval_dir, sg_cache_dir, image_names, dataset, split, cfg,
        questions_path=spatial_path,
    )
    (output_dir / "node_recall_report.json").write_text(
        json.dumps(node_report, indent=2), encoding="utf-8",
    )
    return node_report


def run_ablation_eval(
    source_eval_dir: Path,
    output_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    row: dict,
    *,
    limit: int = 0,
    config_dir: Optional[Path] = None,
    skip_if_complete: bool = False,
) -> dict:
    """Replay ablation configuration and write metrics to output_dir."""
    source_eval_dir = source_eval_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if row.get("use_primary_eval"):
        from shutil import copy2

        for name in ("summary.json", "node_recall_report.json", "spatial_ceiling.json"):
            src = source_eval_dir / name
            if src.is_file():
                copy2(src, output_dir / name)
        manifest = {
            "configuration": row["configuration"],
            "slug": row["slug"],
            "source_eval_dir": str(source_eval_dir),
            "mode": "primary_eval_copy",
        }
        (output_dir / "ablation_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8",
        )
        node_metrics, _, _ = load_node_recall_metrics(
            output_dir, dataset, split, cfg,
        )
        from graphspar3d.benchmark.paper_metrics import load_qa_accuracy

        qa_acc, _ = load_qa_accuracy(output_dir)
        return {
            "configuration": row["configuration"],
            "duplicate_rate": node_metrics.get("duplicate_rate"),
            "object_recall": node_metrics.get("object_recall"),
            "qa_accuracy": qa_acc,
            "num_images": node_metrics.get("num_images", 0),
            "status": "ok",
        }

    summary_path = output_dir / "summary.json"
    if skip_if_complete and summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        node_report_path = output_dir / "node_recall_report.json"
        if not node_report_path.is_file() or node_report_path.stat().st_size == 0:
            node_report = repair_node_recall(source_eval_dir, output_dir, dataset, split, cfg)
        else:
            node_report = json.loads(node_report_path.read_text(encoding="utf-8"))
        aggregate = node_report.get("aggregate", {})
        return {
            "configuration": row["configuration"],
            "duplicate_rate": aggregate.get("duplicate_rate"),
            "object_recall": aggregate.get("object_recall"),
            "qa_accuracy": summary.get("accuracy"),
            "num_images": node_report.get("num_images", 0),
            "status": "ok",
            "skipped_replay": True,
        }

    spatial_path = resolve_eval_questions_path(cfg, eval_dir=source_eval_dir)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    image_names = sorted(by_image.keys())
    if limit > 0:
        image_names = image_names[:limit]

    all_result_rows: List[dict] = []
    skipped = 0
    processed = 0
    sg_cache_dir = output_dir / "scene_graphs"
    sg_cache_dir.mkdir(parents=True, exist_ok=True)

    for image_fn in image_names:
        folder = source_eval_dir / image_folder_name(image_fn)
        if not folder.is_dir():
            continue
        qs = by_image[image_fn]
        scene_graph, skip_reason = replay_ablation_on_image(
            folder, qs, cfg, row, config_dir=config_dir, scenes_by_index=scenes_by_index,
        )
        if scene_graph is None:
            skipped += 1
            logger.warning("Skip %s: %s", image_fn, skip_reason)
            continue

        idx = qs[0].get("image_index")
        gt_graph = None
        if idx is not None and idx in scenes_by_index:
            gt_graph = build_gt_scene_graph(scenes_by_index[idx], include_occlusion=True)

        preds = answer_questions(
            scene_graph, qs, probabilistic=False, gt_scene_graph=gt_graph, log_questions=False,
        )
        for pred, q in zip(preds, qs):
            pred["ground_truth"] = q.get("answer")
            pred["qid"] = q.get("qid")
        all_result_rows.extend(
            build_result_records(
                image_fn,
                str(folder / "image.png"),
                preds,
                has_ground_truth=True,
            )
        )

        sg_out = sg_cache_dir / f"{image_folder_name(image_fn)}.json"
        sg_out.write_text(json.dumps(scene_graph, indent=2), encoding="utf-8")
        processed += 1
        if processed % 50 == 0:
            logger.info("  processed %d / %d images", processed, len(image_names))

    summary = aggregate_summary(all_result_rows)
    summary["configuration"] = row["configuration"]
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "clevr_results.json").write_text(
        json.dumps(all_result_rows, indent=2), encoding="utf-8",
    )

    manifest = {
        "configuration": row["configuration"],
        "slug": row["slug"],
        "source_eval_dir": str(source_eval_dir),
        "mode": "replay",
        "processed_images": processed,
        "skipped_images": skipped,
    }
    (output_dir / "ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8",
    )

    node_report = {"num_images": 0, "error": "no images processed"}
    if processed > 0:
        node_report = compute_node_recall_for_cached_graphs(
            source_eval_dir,
            sg_cache_dir,
            image_names[:processed],
            dataset,
            split,
            cfg,
            questions_path=spatial_path,
        )
        (output_dir / "node_recall_report.json").write_text(
            json.dumps(node_report, indent=2), encoding="utf-8",
        )

    aggregate = node_report.get("aggregate", {})
    return {
        "configuration": row["configuration"],
        "duplicate_rate": aggregate.get("duplicate_rate"),
        "object_recall": aggregate.get("object_recall"),
        "qa_accuracy": summary.get("accuracy"),
        "num_images": processed,
        "skipped_images": skipped,
        "status": "ok" if processed > 0 else "unavailable",
        "error": None if processed > 0 else (
            "no images had pre_filter_bootstrap.json — re-run pipeline or "
            "tools/ablation/run_mask_ablation_eval.py after bootstrap snapshots exist"
        ),
    }


def discover_ablation_dirs(base_dir: Path) -> Dict[str, Path]:
    """Map configuration name -> eval directory under outputs/paper/ablation."""
    mapping: Dict[str, Path] = {}
    if not base_dir.is_dir():
        return mapping
    for child in sorted(base_dir.iterdir()):
        if not child.is_dir():
            continue
        manifest = child / "ablation_manifest.json"
        if manifest.is_file():
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            mapping[payload.get("configuration", child.name)] = child
        else:
            mapping[child.name] = child
    return mapping
