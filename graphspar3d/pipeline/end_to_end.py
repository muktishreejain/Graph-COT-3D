"""
GraphSpaR3D end-to-end runner for one image.

Image -> SAM 2.1 AMG masks -> attributes (DINOv2 shape head, HSV colour) -> VGGT geometry
-> 3D lifting -> probabilistic scene graph -> (optional) symbolic reasoning, counterfactual
validation, Graph-CoT and Qwen2.5-VL explanation for a question.

Usage (from the repository root):
    python tools/run_pipeline.py --image examples/images/clevr_sample_1.png --device cuda
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import yaml

from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.pipeline_io.schema import RunSummaryPayload


def _setup_logging(level: str = "INFO") -> None:
    fmt = "%(asctime)s [%(levelname)-8s] %(name)s — %(message)s"
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format=fmt, datefmt="%H:%M:%S")
    for noisy in ("transformers", "huggingface_hub", "urllib3", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _load_config(config_dir: Path) -> dict:
    from graphspar3d.pipeline_io.config import load_merged_config
    return load_merged_config(config_dir)


def _select_device(requested: str) -> str:
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    if requested.startswith("cuda"):
        logging.getLogger("main").warning("CUDA unavailable — using CPU")
    return "cpu"


def run_pipeline(
    image_path: Path,
    output_base: Path,
    config_dir: Path,
    device: str = "cuda",
    log_level: str = "INFO",
    out: OutputManager | None = None,
    viz_mode: str | None = None,
    shape_checkpoint: Path | None = None,
    question: str | None = None,
    use_qwen: bool = False,
    run_phases_06_09: bool = True,
    skip_visualizations: bool = False,
    runtime_profiler=None,
) -> dict:
    _setup_logging(log_level)
    logger = logging.getLogger("main")
    image_path = Path(image_path).resolve()
    if not image_path.exists():
        raise FileNotFoundError(image_path)

    cfg = _load_config(config_dir)
    if viz_mode:
        cfg.setdefault("viz", {})["mode"] = viz_mode
    device = _select_device(device)

    from graphspar3d.utils.offline_env import configure_offline_mode
    from graphspar3d.utils.checkpoint_paths import (
        resolve_color_classifier,
        resolve_dinov2_dir,
        resolve_material_classifier,
        resolve_shape_classifier,
        resolve_sam2_checkpoint,
        resolve_vggt_cache,
        validate_all_checkpoints,
    )

    offline = cfg.get("offline", {}).get("enabled", True)
    configure_offline_mode(offline)
    if offline:
        validate_all_checkpoints(cfg)

    sam_cfg = cfg.get("sam2", {})
    vggt_cfg = cfg.get("vggt", {})
    sg_cfg = cfg.get("stage05_scene_graph", cfg.get("scene_graph", {}))
    attr_cfg = cfg.get("attributes", {})

    mgr = out or OutputManager.create(output_base)
    logger.info("=" * 70)
    logger.info("GraphSpaR3D — perception and scene-graph construction")
    logger.info("Image : %s", image_path)
    logger.info("Output: %s", mgr.run_dir)
    logger.info("=" * 70)

    t0_all = time.perf_counter()
    summary = RunSummaryPayload(
        run_dir=str(mgr.run_dir),
        image=str(image_path),
        device=device,
        success=False,
        stages={},
    )

    from graphspar3d.utils.gpu_memory import memory_snapshot, release_gpu_memory
    from graphspar3d.utils.memory_report import MemoryTracker

    mem = MemoryTracker()
    mem.record("pipeline_start")
    prof = runtime_profiler

    def _prof_start(name: str) -> None:
        if prof is not None:
            prof.start(name)

    def _prof_end(name: str, **extra) -> None:
        if prof is not None:
            prof.end(name, extra=extra)

    def _gpu_mb() -> float:
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0

    def _write_run_failure(failed_stage: str, exc: Exception) -> None:
        snap = memory_snapshot(f"failed_{failed_stage}")
        reason = "OOM" if isinstance(exc, (OSError, RuntimeError)) and (
            "1455" in str(exc) or "out of memory" in str(exc).lower()
        ) else type(exc).__name__
        failure = {
            "failed_stage": failed_stage,
            "reason": reason,
            "error": str(exc),
            "ram_used_gb": snap.get("ram_used_gb"),
            "vram_used_gb": round(float(snap.get("vram_allocated_mb", 0.0)) / 1024, 2),
            "ram_available_gb": snap.get("ram_available_gb"),
            "swap_used_gb": snap.get("swap_used_gb"),
        }
        mgr.write_json(failure, mgr.run_failure_json)
        mem.record(f"failed_{failed_stage}", extra=failure)
        mem.write(mgr.memory_report_json)
        summary.success = False
        summary.stages[failed_stage] = {"status": "failed", "error": str(exc)}
        mgr.write_run_summary(summary)
        mgr.write_json({"success": False, **failure}, mgr.pipeline_summary_json)

    # ── Stage 1: SAM2 AMG ────────────────────────────────────────────────────
    from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks

    sam_ckpt = str(resolve_sam2_checkpoint(cfg))
    s01_cfg = cfg.get("stage01_masks", {})
    depth_split_cfg = cfg.get("depth_split", {})
    small_obj_cfg = cfg.get("small_object", {})
    under_det_cfg = cfg.get("under_detection_recovery", {})
    _depth_split_keys = (
        "depth_split_min_gap",
        "depth_split_min_gap_abs",
        "min_fragment_area",
        "min_fragment_area_frac",
        "compactness_min",
        "merge_overlap_min",
        "sibling_overlap_merge_min",
    )
    _small_obj_keys = (
        "second_pass_enabled",
        "small_object_area_floor",
        "second_pass_iou_max",
        "second_pass_containment_max",
        "second_pass_chromatic_min",
        "shadow_preserve_compactness_min",
        "multiscale_enabled",
        "multiscale_scale",
        "multiscale_grid",
        "multiscale_sparse_ratio",
        "cc_proposals_enabled",
        "cc_min_saturation",
        "cc_min_area_frac",
        "coverage_recovery_enabled",
        "coverage_min_ratio",
        "coverage_recovery_iou_max",
    )
    _under_det_keys = (
        "depth_variance_pass_enabled",
        "depth_std_grid",
        "depth_std_thresh",
        "depth_gap_coverage_max",
        "depth_gap_recovery_iou_max",
        "occlusion_proxy_pass_enabled",
        "occlusion_proxy_iou_min",
        "occlusion_proxy_iou_max",
    )
    depth_split_kwargs = {k: depth_split_cfg[k] for k in _depth_split_keys if k in depth_split_cfg}
    small_obj_kwargs = {k: small_obj_cfg[k] for k in _small_obj_keys if k in small_obj_cfg}
    under_det_kwargs = {k: under_det_cfg[k] for k in _under_det_keys if k in under_det_cfg}
    if "min_mask_area" in small_obj_cfg:
        small_obj_kwargs["min_mask_area"] = small_obj_cfg["min_mask_area"]
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    vggt_before_attrs = bool(s01_cfg.get("vggt_before_attributes", True))
    _s01_reserved = {
        "points_per_side", "vggt_before_attributes",
        "multiscale_enabled", "multiscale_scale", "multiscale_grid", "multiscale_sparse_ratio",
        "cc_proposals_enabled", "cc_min_saturation", "cc_min_area_frac",
        "coverage_recovery_enabled", "coverage_min_ratio", "coverage_recovery_iou_max",
    }
    try:
        _prof_start("01_masks_total")
        stage01 = Stage01Masks(
            checkpoint=sam_ckpt,
            model_cfg=sam_cfg.get("model_cfg", "configs/sam2.1/sam2.1_hiera_s.yaml"),
            points_per_side=int(s01_cfg.get("points_per_side", 32)),
            device=device,
            **{k: v for k, v in s01_cfg.items() if k not in _s01_reserved},
            **depth_split_kwargs,
            **small_obj_kwargs,
            **under_det_kwargs,
        )
        masks = stage01.run(
            image_path, mgr, memory_tracker=mem,
            skip_visualization=skip_visualizations,
            runtime_profiler=prof,
        )
    except Exception as exc:
        _prof_end("01_masks_total", status="failed")
        _write_run_failure("SAM2", exc)
        raise
    _prof_end("01_masks_total", num_masks=len(masks))
    mem.between_stages("after_stage01")
    summary.stages["01_masks"] = {
        "status": "ok",
        "num_masks": len(masks),
        "output": str(mgr.masks_json),
        "overlay": str(mgr.mask_overlay_png),
        "time_s": round(time.perf_counter() - t0, 2),
        "gpu_peak_mb": _gpu_mb(),
    }
    logger.info("[Stage 1] ✓ %d masks", len(masks))
    if stage01._amg.last_small_object_report:
        mgr.write_json(
            stage01._amg.last_small_object_report,
            mgr.masks_dir / "small_object_report.json",
        )
    if stage01._amg.last_coverage_report:
        mgr.write_json(
            stage01._amg.last_coverage_report,
            mgr.masks_dir / "coverage_recovery_report.json",
        )
    if stage01._amg.last_depth_gap_report:
        mgr.write_json(
            stage01._amg.last_depth_gap_report,
            mgr.masks_dir / "depth_gap_recovery_report.json",
        )

    # ── Early VGGT + depth mask refine (before attributes) ────────────────────
    from graphspar3d.psg3d.uncertainty.pipeline.stage03_vggt import Stage03VGGT

    t_vggt = time.perf_counter()
    vggt_ran_early = False
    if vggt_before_attrs:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            _prof_start("03_vggt_early")
            Stage03VGGT(
                hf_model_id=vggt_cfg.get("hf_model_id", "facebook/VGGT-1B"),
                local_cache=str(resolve_vggt_cache(cfg)),
                dtype=vggt_cfg.get("dtype", "float16"),
                device=device,
            ).run(
                image_path, mgr.geometry_dir, memory_tracker=mem,
                skip_visualization=skip_visualizations,
                runtime_profiler=prof,
            )
            vggt_ran_early = True
            _prof_end("03_vggt_early")
        except Exception as exc:
            _prof_end("03_vggt_early", status="failed")
            _write_run_failure("VGGT", exc)
            raise
        if bool(s01_cfg.get("split_enable_depth", True)):
            import numpy as np

            point_map = np.load(mgr.point_map_npz)["point_map"]
            n_before = len(masks)
            masks = stage01.refine_with_pointmap(
                masks, image_path, point_map, mgr,
                skip_visualization=skip_visualizations,
                runtime_profiler=prof,
            )
            depth_report = stage01._amg.last_depth_split_report
            mgr.write_json(depth_report, mgr.masks_dir / "depth_split_report.json")
            if stage01._amg.last_small_object_report:
                mgr.write_json(
                    stage01._amg.last_small_object_report,
                    mgr.masks_dir / "small_object_report.json",
                )
            if len(masks) != n_before:
                summary.stages["01_masks"]["num_masks"] = len(masks)
                summary.stages["01_masks"]["depth_split"] = True
                logger.info("[Stage 1] ✓ %d masks after depth split (was %d)", len(masks), n_before)

    if vggt_ran_early:
        summary.stages["03_vggt_early"] = {
            "status": "ok",
            "output": str(mgr.point_map_npz),
            "time_s": round(time.perf_counter() - t_vggt, 2),
            "gpu_peak_mb": _gpu_mb(),
        }

    # ── Stage 2: Attributes ───────────────────────────────────────────────────
    from graphspar3d.psg3d.uncertainty.pipeline.stage02_attributes import Stage02Attributes

    dino_dir = str(resolve_dinov2_dir(cfg))
    shape_ckpt = shape_checkpoint or resolve_shape_classifier(cfg)
    clevr_attr = cfg.get("attributes", {})
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        _prof_start("02_attributes")
        Stage02Attributes(
            dinov2_path=dino_dir,
            shape_checkpoint=shape_ckpt,
            color_checkpoint=resolve_color_classifier(cfg),
            material_checkpoint=resolve_material_classifier(cfg),
            device=device,
            small_bbox_ratio=float(attr_cfg.get("small_bbox_ratio", 0.65)),
            debug_dir=mgr.attributes_dir,
            use_crop_hygiene=bool(attr_cfg.get("use_crop_hygiene", True)),
            crop_mode=str(attr_cfg.get("crop_mode", "scene_bbox")),
            color_reliable_threshold=float(clevr_attr.get("color_reliable_threshold", 0.55)),
            material_reliable_threshold=float(clevr_attr.get("material_reliable_threshold", 0.55)),
            predict_material=bool(clevr_attr.get("predict_material", False)),
        ).run(
            out=mgr, image_path=image_path, memory_tracker=mem,
            skip_visualization=skip_visualizations,
            runtime_profiler=prof,
        )
    except Exception as exc:
        _prof_end("02_attributes", status="failed")
        _write_run_failure("DINOv2", exc)
        raise
    release_gpu_memory("after_stage02")
    mem.between_stages("after_stage02")
    _prof_end("02_attributes")
    summary.stages["02_attributes"] = {
        "status": "ok",
        "output": str(mgr.attributes_json),
        "time_s": round(time.perf_counter() - t0, 2),
        "gpu_peak_mb": _gpu_mb(),
    }

    # ── Stage 3: VGGT (if not early) + lifting ────────────────────────────────
    from graphspar3d.psg3d.uncertainty.pipeline.stage04_mask_projection import Stage04MaskProjection

    t0 = time.perf_counter()
    _prof_start("03_geometry_lift")
    if not vggt_ran_early:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        try:
            _prof_start("03_vggt_late")
            Stage03VGGT(
                hf_model_id=vggt_cfg.get("hf_model_id", "facebook/VGGT-1B"),
                local_cache=str(resolve_vggt_cache(cfg)),
                dtype=vggt_cfg.get("dtype", "float16"),
                device=device,
            ).run(
                image_path, mgr.geometry_dir, memory_tracker=mem,
                skip_visualization=skip_visualizations,
                runtime_profiler=prof,
            )
            _prof_end("03_vggt_late")
        except Exception as exc:
            _prof_end("03_vggt_late", status="failed")
            _write_run_failure("VGGT", exc)
            raise

    objects_3d = Stage04MaskProjection(
        min_points_threshold=cfg.get("stage04_mask_projection", {}).get("min_points_threshold", 50),
        fallback_to_2d=cfg.get("stage04_mask_projection", {}).get("fallback_to_2d", True),
    ).run(
        masks_json_path=mgr.masks_json,
        npz_path=mgr.point_map_npz,
        output_dir=mgr.geometry_dir,
        image_path=image_path,
        attributes_json_path=mgr.attributes_json,
    )

    attr_payload = mgr.read_json(mgr.attributes_json)
    from graphspar3d.pipeline_io.config import load_perception_config

    objects_3d_dict = {oid: o.to_dict() for oid, o in objects_3d.items()}
    masks_list = mgr.read_json(mgr.masks_json)["masks"]
    masks_by_id = {m["id"]: m for m in masks_list}
    img_h, img_w = mgr.read_json(mgr.masks_json)["image_size"]
    perception_cfg_obj = load_perception_config(cfg)
    perception_cfg_dict = {
        **perception_cfg_obj.__dict__,
        "size_estimation": cfg.get("size_estimation", {}),
    }
    perception_table: list = []

    if perception_cfg_obj.any_enabled():
        import numpy as np
        from graphspar3d.musep.perception.apply import apply_perception_refinement, log_before_after_table

        point_map = np.load(mgr.point_map_npz)["point_map"]
        _prof_start("perception_refinement")
        refined, perception_table = apply_perception_refinement(
            attr_payload["objects"],
            objects_3d_dict,
            masks_by_id,
            point_map,
            (img_h, img_w),
            mgr.masks_dir,
            perception_cfg_dict,
        )
        log_before_after_table(perception_table)
        mgr.write_json(
            {"objects": perception_table},
            mgr.attributes_dir / "shape_refinement_report.json",
        )
        mgr.write_json(
            [{"id": a["id"], "size_prediction": a.get("size_prediction"), "size_confidence": a.get("size_confidence")}
             for a in refined],
            mgr.attributes_dir / "size_eval.json",
        )
        _prof_end("perception_refinement", num_objects=len(refined))
    else:
        from graphspar3d.utils.attribute_refinement import refine_attributes_from_geometry
        refined = refine_attributes_from_geometry(attr_payload["objects"], objects_3d_dict)

    attr_payload["objects"] = refined
    mgr.write_json(attr_payload, mgr.attributes_json)

    lift_data = mgr.read_json(mgr.objects_3d_json)
    for oid, od in lift_data["objects"].items():
        match = next((a for a in refined if a["id"] == oid), None)
        if match:
            od["label"] = match["object_name"]
    mgr.write_json(lift_data, mgr.objects_3d_json)

    summary.stages["03_geometry"] = {
        "status": "ok",
        "num_objects": len(objects_3d),
        "objects_3d": str(mgr.objects_3d_json),
        "visualization": str(mgr.geometry_overlay_png),
        "time_s": round(time.perf_counter() - t0, 2),
        "gpu_peak_mb": _gpu_mb(),
    }
    _prof_end("03_geometry_lift", num_objects=len(objects_3d))

    # ── Stage 4: Object registry ──────────────────────────────────────────────
    from graphspar3d.utils.object_registry import build_object_registry

    t0 = time.perf_counter()
    _prof_start("04_object_registry")
    registry = build_object_registry(
        lift_data["objects"], refined, {m["id"]: m for m in masks_list},
    )
    mgr.write_json(registry, mgr.object_registry_json)
    mgr.write_json(
        {
            "objects_3d": lift_data["objects"],
            "attributes": refined,
            "masks": masks_list,
            "image_size": [img_h, img_w],
            "image_path": str(image_path),
        },
        mgr.object_registry_dir / "pre_filter_bootstrap.json",
    )
    _prof_end("04_object_registry", num_objects=len(registry.get("objects", [])))
    summary.stages["04_object_registry"] = {
        "status": "ok",
        "output": str(mgr.object_registry_json),
        "time_s": round(time.perf_counter() - t0, 2),
    }

    # ── Background fragment rejection (before dedup) ─────────────────────────
    from graphspar3d.utils.spatial_relations import load_masks_for_objects
    object_masks = load_masks_for_objects(masks_list, mgr.masks_dir, (img_h, img_w))
    bg_cfg = cfg.get("background_filter", {})
    from graphspar3d.musep.perception.background_filter import BackgroundFilterConfig, reject_background_fragments

    _prof_start("background_filter")
    bf_cfg = BackgroundFilterConfig(
        enabled=bool(bg_cfg.get("enabled", True)),
        min_area_frac=float(bg_cfg.get("min_area_frac", 0.22)),
        max_geometry_reliability=float(bg_cfg.get("max_geometry_reliability", 0.40)),
        min_depth_std=float(bg_cfg.get("min_depth_std", 0.06)),
        min_bbox_coverage=float(bg_cfg.get("min_bbox_coverage", 0.18)),
        require_floor_contact=bool(bg_cfg.get("require_floor_contact", True)),
        floor_cy_norm_min=float(bg_cfg.get("floor_cy_norm_min", 0.50)),
    )
    objects_3d_dict, refined, bg_report = reject_background_fragments(
        lift_data["objects"],
        refined,
        masks_by_id,
        object_masks,
        image_size=(img_h, img_w),
        cfg=bf_cfg,
    )
    if bg_report.get("removed_count", 0) > 0:
        lift_data["objects"] = objects_3d_dict
        mgr.write_json(lift_data, mgr.objects_3d_json)
        attr_payload["objects"] = refined
        mgr.write_json(attr_payload, mgr.attributes_json)
        masks_list = [m for m in masks_list if m["id"] not in bg_report["removed_ids"]]
        mgr.write_json({"masks": masks_list, "image_size": [img_h, img_w]}, mgr.masks_json)
        object_masks = {k: v for k, v in object_masks.items() if k not in bg_report["removed_ids"]}
    mgr.write_json(bg_report, mgr.object_registry_dir / "background_filter_report.json")
    _prof_end("background_filter", removed=bg_report.get("removed_count", 0))

    # ── Harmful phantom suppression (after background filter, before dedup) ───
    pf_cfg_dict = cfg.get("phantom_filter", {})
    from graphspar3d.musep.perception.phantom_filter import PhantomFilterConfig, reject_harmful_phantoms

    _prof_start("phantom_filter")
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
    objects_3d_dict, refined, pf_report = reject_harmful_phantoms(
        objects_3d_dict,
        refined,
        masks_by_id,
        object_masks,
        image_size=(img_h, img_w),
        cfg=pf_cfg,
    )
    if pf_report.get("removed_count", 0) > 0:
        lift_data["objects"] = objects_3d_dict
        mgr.write_json(lift_data, mgr.objects_3d_json)
        attr_payload["objects"] = refined
        mgr.write_json(attr_payload, mgr.attributes_json)
        masks_list = [m for m in masks_list if m["id"] not in pf_report["removed_ids"]]
        mgr.write_json({"masks": masks_list, "image_size": [img_h, img_w]}, mgr.masks_json)
        object_masks = {k: v for k, v in object_masks.items() if k not in pf_report["removed_ids"]}
    mgr.write_json(pf_report, mgr.object_registry_dir / "phantom_filter_report.json")
    _prof_end("phantom_filter", removed=pf_report.get("removed_count", 0))

    # ── Dedup before scene graph ──────────────────────────────────────────────
    dedup_cfg = cfg.get("dedup", {})
    from graphspar3d.musep.perception.dedup import deduplicate_objects

    _prof_start("dedup")
    dedup_strategy = str(dedup_cfg.get("strategy", "graph_aware"))
    objects_3d_dict, refined, dedup_report = deduplicate_objects(
        lift_data["objects"],
        refined,
        masks_by_id,
        object_masks,
        strategy=dedup_strategy,
        iou_threshold=float(dedup_cfg.get("dedup_iou_threshold", 0.75)),
        centroid_distance=float(dedup_cfg.get("dedup_centroid_distance", 0.08)),
        attribute_match_weight=float(dedup_cfg.get("dedup_attribute_match_weight", 0.25)),
        containment_threshold=float(dedup_cfg.get("dedup_containment_threshold", 0.85)),
        depth_distance=float(dedup_cfg.get("dedup_depth_distance", 0.06)),
        graph_iou_threshold=float(dedup_cfg.get("graph_dedup_iou_threshold", 0.45)),
    )
    if dedup_report.get("removed_duplicates"):
        lift_data["objects"] = objects_3d_dict
        mgr.write_json(lift_data, mgr.objects_3d_json)
        attr_payload["objects"] = refined
        mgr.write_json(attr_payload, mgr.attributes_json)
        masks_list = [m for m in masks_list if m["id"] not in dedup_report["removed_duplicates"]]
        mgr.write_json({"masks": masks_list, "image_size": [img_h, img_w]}, mgr.masks_json)
        object_masks = {k: v for k, v in object_masks.items() if k not in dedup_report["removed_duplicates"]}
    mgr.write_json(dedup_report, mgr.object_registry_dir / "dedup_report.json")
    _prof_end("dedup", removed=len(dedup_report.get("removed_duplicates", [])))

    # ── Contiguous node ids (obj_00..obj_{n-1}) after any removal/dedup ───────
    from graphspar3d.psg3d.graph.node_identity import renumber_pipeline_objects

    objects_3d_dict, refined, masks_list, id_map = renumber_pipeline_objects(
        objects_3d_dict, refined, masks_list,
    )
    if id_map:
        lift_data["objects"] = objects_3d_dict
        mgr.write_json(lift_data, mgr.objects_3d_json)
        attr_payload["objects"] = refined
        mgr.write_json(attr_payload, mgr.attributes_json)
        mgr.write_json({"masks": masks_list, "image_size": [img_h, img_w]}, mgr.masks_json)
        object_masks = load_masks_for_objects(masks_list, mgr.masks_dir, (img_h, img_w))
        masks_by_id = {m["id"]: m for m in masks_list}
        mgr.write_json({"id_map": id_map}, mgr.object_registry_dir / "node_renumber_report.json")
        if mgr.shape_debug_json.is_file():
            from graphspar3d.psg3d.graph.node_identity import remap_shape_debug
            sd = json.loads(mgr.shape_debug_json.read_text(encoding="utf-8"))
            mgr.write_json(remap_shape_debug(sd, id_map), mgr.shape_debug_json)

    # ── Stage 5: Scene graph ──────────────────────────────────────────────────
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph

    t0 = time.perf_counter()
    _prof_start("05_scene_graph")
    scene_graph_ok = True
    try:
        Stage05SceneGraph(**sg_cfg).run(
            objects_3d_json_path=mgr.objects_3d_json,
            masks_dir=mgr.masks_dir,
            output_dir=mgr.scene_graph_dir,
            image_path=image_path,
            attributes_json_path=mgr.attributes_json,
            skip_visualization=skip_visualizations,
        )
    except Exception as exc:
        scene_graph_ok = False
        mgr.write_phase_error("05_scene_graph", exc, phase_name="05_scene_graph")
        logger.error("[Stage 05] Scene graph failed: %s", exc)

    if scene_graph_ok and not skip_visualizations:
        try:
            from graphspar3d.pipeline_io.config import load_viz_config
            from graphspar3d.visualization.scene_graph_3d import SceneGraph3DVisualizer
            viz_cfg = load_viz_config(cfg)
            SceneGraph3DVisualizer().run(
                image_path=image_path,
                masks_json=mgr.masks_json,
                scene_graph_json=mgr.scene_graph_json,
                output_dir=mgr.scene_graph_dir,
                viz_mode=viz_cfg.mode,
                save_3d_views=viz_cfg.save_3d_views,
            )
        except Exception as exc:
            logger.warning("3D scene graph viz failed: %s", exc)

    sg = mgr.read_json(mgr.scene_graph_json) if mgr.scene_graph_json.exists() else {"nodes": [], "edges": []}
    _prof_end("05_scene_graph", num_nodes=len(sg.get("nodes", [])) if scene_graph_ok else 0)
    summary.stages["05_scene_graph"] = {
        "status": "ok" if scene_graph_ok else "failed",
        "output": str(mgr.scene_graph_json),
        "time_s": round(time.perf_counter() - t0, 2),
        "gpu_peak_mb": _gpu_mb(),
        "num_edges": len(sg.get("edges", [])),
        "num_nodes": len(sg.get("nodes", [])),
        **({"error": "see 05_scene_graph/error.json"} if not scene_graph_ok else {}),
    }

    total = round(time.perf_counter() - t0_all, 2)
    summary.success = True
    summary.runtime = {"total_s": total, "stage_times_s": {k: v.get("time_s", 0) for k, v in summary.stages.items()}}
    summary.meta = {
        "object_count": len(objects_3d),
        "edge_count": len(sg.get("edges", [])),
        "model_versions": {
            "sam2": sam_cfg.get("checkpoint", "checkpoints/sam2/sam2.1_hiera_small.pt"),
            "dinov2": dino_dir,
            "vggt": vggt_cfg.get("local_cache", "checkpoints/vggt"),
        },
        "shape_debug": str(mgr.shape_debug_json),
        "object_registry": str(mgr.object_registry_json),
        "perception_refinement": perception_table,
    }
    mgr.write_run_summary(summary)

    from graphspar3d.utils.final_objects import build_final_objects

    registry = mgr.read_json(mgr.object_registry_json)
    mgr.write_json(build_final_objects(refined, registry), mgr.final_objects_json)
    mem.record("phase1_complete", extra={
        "gpu_peak_mb": _gpu_mb(),
        "object_count": len(objects_3d),
    })
    mem.write(mgr.memory_report_json)
    mgr.write_json({
        "success": True,
        "run_dir": str(mgr.run_dir),
        "stages": summary.stages,
        "runtime": summary.runtime,
    }, mgr.pipeline_summary_json)

    result = summary.to_dict()
    result["run_dir"] = str(mgr.run_dir)
    result["total_time"] = total
    result["memory"] = {
        "peak_ram_gb": mem.peak_ram_gb,
        "peak_vram_mb": mem.peak_vram_mb,
        "report": str(mgr.memory_report_json),
    }
    logger.info("Phase 1 complete in %.1f s — %d objects", total, len(objects_3d))

    if runtime_profiler is not None:
        runtime_profiler.end("pipeline_total", total_s=total, num_objects=len(objects_3d))

    if run_phases_06_09:
        from graphspar3d.pipeline.phases2_5 import DEFAULT_QUESTION, run_phases2_5

        q = question or DEFAULT_QUESTION
        logger.info("Continuing to Phases 06–09 (question=%r, use_qwen=%s)", q, use_qwen)
        try:
            if not mgr.scene_graph_json.exists():
                raise FileNotFoundError(
                    f"Scene graph missing at {mgr.scene_graph_json} — Stage 05 did not produce output"
                )
            p25 = run_phases2_5(
                scene_graph_path=mgr.scene_graph_json,
                question=q,
                out=mgr,
                config=cfg,
                use_qwen=use_qwen,
            )
            result["phases2_5"] = p25
            result["phase_execution"] = p25.get("phase_execution", [])
            result["final_answer"] = p25.get("final_answer")
            summary.phases = p25.get("phases", {})
            summary.meta["question"] = q
            summary.meta["phases2_5_success"] = p25.get("success", False)
            summary.meta["answer"] = p25.get("final_answer", {}).get("answer")
            mgr.patch_run_summary({
                "phases": p25.get("phases", {}),
                "phase_execution": p25.get("phase_execution", []),
                "meta": {
                    "question": q,
                    "phases2_5_success": p25.get("success", False),
                    "answer": p25.get("final_answer", {}).get("answer"),
                },
            })
        except Exception as exc:
            logger.error("Phases 06–09 orchestration failed: %s", exc)
            result["phases2_5_error"] = str(exc)
            from graphspar3d.pipeline.phases2_5 import _stub_answer, _stub_counterfactual_report, _stub_final_answer, _stub_graph_cot, _stub_reasoning_trace, _stub_evidence
            from graphspar3d.pipeline_io.output_manager import StageDir

            q = question or DEFAULT_QUESTION
            err = str(exc)
            mgr.write_json(_stub_reasoning_trace(q, err), mgr.reasoning_trace_json)
            mgr.write_json(_stub_evidence(q), mgr.evidence_subgraph_json)
            mgr.write_json(_stub_counterfactual_report(q, err), mgr.counterfactual_report_json)
            stub_cot = _stub_graph_cot(q, err)
            mgr.write_json(stub_cot, mgr.graph_cot_trace_json)
            mgr.write_json(stub_cot, mgr.graph_cot_json)
            mgr.write_final_answer(_stub_final_answer(q, err))
            for stage in (StageDir.REASONING, StageDir.COUNTERFACTUAL, StageDir.GRAPH_COT, StageDir.QWEN):
                mgr.write_phase_error(stage, exc, phase_name=stage.value)

    return result


def main() -> None:
    p = argparse.ArgumentParser(description="SAM2-Centric Phase 1 Pipeline")
    p.add_argument("--image", required=True)
    p.add_argument("--output_dir", default="outputs")
    p.add_argument("--config_dir", default="configs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--log_level", default="INFO")
    p.add_argument(
        "--shape_checkpoint",
        default=None,
        help="CLEVR-trained shape head (default: checkpoints/shape_classifier_best.pth)",
    )
    p.add_argument(
        "--question",
        default=None,
        help="CLEVR-style question for Phases 06–09 (default: count objects)",
    )
    p.add_argument("--no_qwen", action="store_true", help="Skip Qwen LLM in Phase 09")
    p.add_argument(
        "--skip_phases_06_09",
        action="store_true",
        help="Run Phase 1 only (masks through scene graph)",
    )
    args = p.parse_args()
    sys.path.insert(0, str(PROJECT_ROOT))
    shape_ckpt = Path(args.shape_checkpoint) if args.shape_checkpoint else None
    logger = logging.getLogger("main")
    mgr = None
    try:
        summary = run_pipeline(
            Path(args.image),
            PROJECT_ROOT / args.output_dir,
            PROJECT_ROOT / args.config_dir,
            args.device,
            args.log_level,
            shape_checkpoint=shape_ckpt,
            question=args.question,
            use_qwen=not args.no_qwen,
            run_phases_06_09=not args.skip_phases_06_09,
        )
        print(json.dumps(summary, indent=2))
        sys.exit(0 if summary.get("success") else 1)
    except Exception as exc:
        import traceback
        from graphspar3d.pipeline_io.output_manager import OutputManager
        from graphspar3d.utils.gpu_memory import memory_snapshot

        tb = traceback.format_exc()
        logger.error("Pipeline failed: %s", exc)
        if mgr is None:
            runs = sorted((PROJECT_ROOT / args.output_dir).glob("run_*"))
            run_dir = runs[-1] if runs else PROJECT_ROOT / args.output_dir / "run_failed"
            mgr = OutputManager.open_run(run_dir)
        snap = memory_snapshot("failed")
        failure = {
            "success": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": tb,
            "image": str(Path(args.image).resolve()),
            "ram_used_gb": snap.get("ram_used_gb"),
            "vram_used_gb": round(float(snap.get("vram_allocated_mb", 0.0)) / 1024, 2),
        }
        if not mgr.run_failure_json.exists():
            mgr.write_json(failure, mgr.run_failure_json)
        print(json.dumps(failure, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
