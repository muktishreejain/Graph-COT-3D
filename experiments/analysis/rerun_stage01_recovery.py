#!/usr/bin/env python3
"""Re-run stage01 (+ depth refine) on eval images with recovery config."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--out_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "under_detection_recovery" / "n50")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from graphspar3d.benchmark.dataset_paths import load_clevr_config
    from graphspar3d.benchmark.analysis.mask_proposal_eval import compute_mask_proposal_recall
    from graphspar3d.benchmark.question_loader import image_folder_name
    from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
    from graphspar3d.pipeline_io.config import load_merged_config
    from graphspar3d.pipeline_io.config import PROJECT_ROOT as PR
    from graphspar3d.pipeline_io.output_manager import OutputManager
    from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks
    from graphspar3d.psg3d.uncertainty.pipeline.stage03_vggt import Stage03VGGT
    from graphspar3d.utils.checkpoint_paths import resolve_sam2_checkpoint

    cfg = load_clevr_config(args.config)
    merged = load_merged_config(PR / "configs")
    merged.update(cfg)

    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    images = sorted(by_image.keys())[: args.limit]

    source = args.source_dir.resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    s01_cfg = merged.get("stage01_masks", {})
    small_obj_cfg = merged.get("small_object", {})
    under_det_cfg = merged.get("under_detection_recovery", {})
    depth_split_cfg = merged.get("depth_split", {})

    _depth_split_keys = (
        "depth_split_min_gap", "depth_split_min_gap_abs", "min_fragment_area",
        "min_fragment_area_frac", "compactness_min", "merge_overlap_min",
        "sibling_overlap_merge_min",
    )
    _small_obj_keys = (
        "second_pass_enabled", "small_object_area_floor", "second_pass_iou_max",
        "second_pass_containment_max", "second_pass_chromatic_min",
        "shadow_preserve_compactness_min", "multiscale_enabled", "multiscale_scale",
        "multiscale_grid", "multiscale_sparse_ratio", "cc_proposals_enabled",
        "cc_min_saturation", "cc_min_area_frac", "coverage_recovery_enabled",
        "coverage_min_ratio", "coverage_recovery_iou_max",
    )
    _under_det_keys = (
        "depth_variance_pass_enabled", "depth_std_grid", "depth_std_thresh",
        "depth_gap_coverage_max", "depth_gap_recovery_iou_max",
        "occlusion_proxy_pass_enabled", "occlusion_proxy_iou_min", "occlusion_proxy_iou_max",
    )
    kwargs = {
        **{k: v for k, v in s01_cfg.items() if k not in {"points_per_side", "vggt_before_attributes"}},
        **{k: depth_split_cfg[k] for k in _depth_split_keys if k in depth_split_cfg},
        **{k: small_obj_cfg[k] for k in _small_obj_keys if k in small_obj_cfg},
        **{k: under_det_cfg[k] for k in _under_det_keys if k in under_det_cfg},
    }
    if "min_mask_area" in small_obj_cfg:
        kwargs["min_mask_area"] = small_obj_cfg["min_mask_area"]

    sam_ckpt = str(resolve_sam2_checkpoint(merged))
    stage01 = Stage01Masks(
        checkpoint=sam_ckpt,
        points_per_side=int(s01_cfg.get("points_per_side", 32)),
        device="cuda",
        **kwargs,
    )

    reports = []
    for i, image_fn in enumerate(images):
        src_folder = source / image_folder_name(image_fn)
        dst_folder = out / image_folder_name(image_fn)
        if not src_folder.is_dir():
            continue
        if dst_folder.exists() and not args.force:
            print(f"[{i+1}/{len(images)}] skip {image_fn}")
            continue
        if dst_folder.exists():
            shutil.rmtree(dst_folder)
        shutil.copytree(src_folder, dst_folder, ignore=shutil.ignore_patterns("01_masks"))

        image_path = dst_folder / "image.png"
        if not image_path.is_file():
            geom = json.loads((dst_folder / "03_geometry" / "objects_3d.json").read_text())
            ip = geom.get("image_path")
            if ip:
                image_path = Path(ip)

        mgr = OutputManager(dst_folder)
        masks = stage01.run(image_path, mgr, skip_visualization=True)

        pm_path = dst_folder / "03_geometry" / "point_map.npz"
        if pm_path.is_file():
            point_map = Stage03VGGT.load_from_npz(pm_path)
            masks = stage01.refine_with_pointmap(masks, image_path, point_map, mgr, skip_visualization=True)

        small_rep = stage01._amg.last_small_object_report
        gap_rep = stage01._amg.last_depth_gap_report
        reports.append({
            "image_filename": image_fn,
            "num_masks": len(masks),
            "small_object": small_rep,
            "depth_gap": gap_rep,
        })
        print(f"[{i+1}/{len(images)}] {image_fn} -> {len(masks)} masks")

    from graphspar3d.benchmark.dataset_paths import resolve_paths
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }
    eval_images = [fn for fn in images if (out / image_folder_name(fn)).is_dir()]
    recall = compute_mask_proposal_recall(out, scenes, eval_images, stage="01_masks")
    summary = {
        "images_processed": len(reports),
        "mask_recall": recall.get("aggregate", {}),
        "per_image_reports": reports,
    }
    (out / "stage01_recovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(recall.get("aggregate", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
