#!/usr/bin/env python3
"""Run stage01 with one recovery mechanism enabled at a time (isolated ROI)."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Profiles: each enables ONE change vs conservative baseline (clevr.yaml-like).
ISOLATION_PROFILES = {
    "baseline": {
        "stage01_masks": {
            "points_per_side": 32,
            "pred_iou_thresh": 0.92,
            "min_area_frac": 0.001,
            "multiscale_grid": 4,
        },
        "small_object": {
            "min_mask_area": 80,
            "small_object_area_floor": 120,
            "second_pass_iou_max": 0.35,
            "second_pass_containment_max": 0.45,
            "multiscale_enabled": True,
            "cc_proposals_enabled": True,
            "coverage_recovery_enabled": True,
        },
        "under_detection_recovery": {
            "depth_variance_pass_enabled": False,
            "occlusion_proxy_pass_enabled": False,
        },
    },
    "amg_dense": {
        "stage01_masks": {
            "points_per_side": 40,
            "pred_iou_thresh": 0.88,
            "min_area_frac": 0.0006,
            "multiscale_grid": 6,
            "multiscale_sparse_ratio": 0.55,
        },
        "small_object": {"min_mask_area": 80},
        "under_detection_recovery": {
            "depth_variance_pass_enabled": False,
            "occlusion_proxy_pass_enabled": False,
        },
    },
    "min_mask_area": {
        "small_object": {"min_mask_area": 60, "small_object_area_floor": 80},
        "under_detection_recovery": {
            "depth_variance_pass_enabled": False,
            "occlusion_proxy_pass_enabled": False,
        },
    },
    "multiscale_dense": {
        "stage01_masks": {"multiscale_grid": 6, "multiscale_sparse_ratio": 0.55},
        "under_detection_recovery": {
            "depth_variance_pass_enabled": False,
            "occlusion_proxy_pass_enabled": False,
        },
    },
    "second_pass_relaxed": {
        "small_object": {
            "second_pass_iou_max": 0.42,
            "second_pass_containment_max": 0.50,
        },
        "under_detection_recovery": {
            "depth_variance_pass_enabled": False,
            "occlusion_proxy_pass_enabled": False,
        },
    },
    "occlusion_proxy": {
        "under_detection_recovery": {
            "occlusion_proxy_pass_enabled": True,
            "occlusion_proxy_iou_min": 0.15,
            "occlusion_proxy_iou_max": 0.55,
            "depth_variance_pass_enabled": False,
        },
    },
    "depth_gap": {
        "under_detection_recovery": {
            "depth_variance_pass_enabled": True,
            "depth_std_grid": 8,
            "depth_std_thresh": 0.035,
            "depth_gap_coverage_max": 0.30,
            "depth_gap_recovery_iou_max": 0.35,
            "occlusion_proxy_pass_enabled": False,
        },
    },
}


def _deep_merge(base: dict, patch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profiles", nargs="+", default=list(ISOLATION_PROFILES.keys()))
    parser.add_argument("--source_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--out_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "under_detection_recovery" / "isolation")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from rerun_stage01_recovery import main as _unused  # noqa: F401 — ensure import path
    from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
    from graphspar3d.benchmark.analysis.mask_proposal_eval import compute_mask_proposal_recall
    from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    images = sorted(by_image.keys())[: args.limit]
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }

    baseline_dir = args.source_dir.resolve()
    baseline_recall = compute_mask_proposal_recall(
        baseline_dir, scenes, images, stage="01_masks",
    )
    b_agg = baseline_recall.get("aggregate", {})

    results = []
    for profile in args.profiles:
        if profile not in ISOLATION_PROFILES:
            print(f"Unknown profile: {profile}")
            continue
        profile_out = args.out_dir.resolve() / profile
        profile_out.mkdir(parents=True, exist_ok=True)

        profile_cfg_path = profile_out / "profile_config.json"
        merged_cfg = _deep_merge(cfg, ISOLATION_PROFILES[profile])
        profile_cfg_path.write_text(json.dumps(ISOLATION_PROFILES[profile], indent=2), encoding="utf-8")

        # Reuse rerun script logic via subprocess-style inline
        import shutil
        from graphspar3d.benchmark.question_loader import image_folder_name
        from graphspar3d.pipeline_io.config import load_merged_config, PROJECT_ROOT as PR
        from graphspar3d.pipeline_io.output_manager import OutputManager
        from graphspar3d.psg3d.uncertainty.pipeline.stage01_masks import Stage01Masks
        from graphspar3d.psg3d.uncertainty.pipeline.stage03_vggt import Stage03VGGT
        from graphspar3d.utils.checkpoint_paths import resolve_sam2_checkpoint

        base_merged = load_merged_config(PR / "configs")
        base_merged.update(merged_cfg)
        s01_cfg = base_merged.get("stage01_masks", {})
        small_obj_cfg = base_merged.get("small_object", {})
        under_det_cfg = base_merged.get("under_detection_recovery", {})
        depth_split_cfg = base_merged.get("depth_split", {})

        kwargs = {}
        skip_keys = {"points_per_side"}
        for section, keys in [
            (s01_cfg, ("points_per_side", "pred_iou_thresh", "stability_score_thresh",
                       "min_area_frac", "multiscale_grid", "multiscale_sparse_ratio",
                       "cc_min_area_frac", "coverage_min_ratio", "coverage_recovery_iou_max")),
            (depth_split_cfg, ("depth_split_min_gap", "depth_split_min_gap_abs", "min_fragment_area",
                               "min_fragment_area_frac", "compactness_min", "merge_overlap_min",
                               "sibling_overlap_merge_min")),
            (small_obj_cfg, ("second_pass_enabled", "small_object_area_floor", "second_pass_iou_max",
                             "second_pass_containment_max", "second_pass_chromatic_min",
                             "shadow_preserve_compactness_min", "multiscale_enabled", "multiscale_scale",
                             "multiscale_grid", "multiscale_sparse_ratio", "cc_proposals_enabled",
                             "cc_min_saturation", "cc_min_area_frac", "coverage_recovery_enabled",
                             "coverage_min_ratio", "coverage_recovery_iou_max")),
            (under_det_cfg, ("depth_variance_pass_enabled", "depth_std_grid", "depth_std_thresh",
                             "depth_gap_coverage_max", "depth_gap_recovery_iou_max",
                             "occlusion_proxy_pass_enabled", "occlusion_proxy_iou_min",
                             "occlusion_proxy_iou_max")),
        ]:
            for k in keys:
                if k in section and k not in skip_keys:
                    kwargs[k] = section[k]
        if "min_mask_area" in small_obj_cfg:
            kwargs["min_mask_area"] = small_obj_cfg["min_mask_area"]

        sam_ckpt = str(resolve_sam2_checkpoint(base_merged))
        stage01 = Stage01Masks(
            checkpoint=sam_ckpt,
            points_per_side=int(s01_cfg.get("points_per_side", 32)),
            device="cuda",
            **kwargs,
        )

        print(f"\n=== Profile: {profile} ===")
        for i, image_fn in enumerate(images):
            src_folder = baseline_dir / image_folder_name(image_fn)
            dst_folder = profile_out / image_folder_name(image_fn)
            if not src_folder.is_dir():
                continue
            if dst_folder.exists():
                if args.force:
                    shutil.rmtree(dst_folder)
                elif (dst_folder / "01_masks" / "masks.json").is_file():
                    continue
            if not dst_folder.exists():
                shutil.copytree(src_folder, dst_folder, ignore=shutil.ignore_patterns("01_masks"))

            image_path = dst_folder / "image.png"
            mgr = OutputManager(dst_folder)
            masks = stage01.run(image_path, mgr, skip_visualization=True)
            pm_path = dst_folder / "03_geometry" / "point_map.npz"
            if pm_path.is_file() and under_det_cfg.get("depth_variance_pass_enabled", False):
                point_map = Stage03VGGT.load_from_npz(pm_path)
                masks = stage01.refine_with_pointmap(
                    masks, image_path, point_map, mgr, skip_visualization=True,
                )
            if (i + 1) % 10 == 0 or i == len(images) - 1:
                print(f"  [{i+1}/{len(images)}] {image_fn} -> {len(masks)} masks")

        eval_images = [fn for fn in images if (profile_out / image_folder_name(fn) / "01_masks" / "masks.json").is_file()]
        recall = compute_mask_proposal_recall(profile_out, scenes, eval_images, stage="01_masks")
        agg = recall.get("aggregate", {})
        row = {
            "profile": profile,
            "object_recall": agg.get("object_recall", 0),
            "object_precision": agg.get("object_precision", 0),
            "over_detection_rate": agg.get("over_detection_rate", 0),
            "under_detection_rate": agg.get("under_detection_rate", 0),
            "total_missed_gt": agg.get("total_missed_gt", 0),
            "total_extra_pred": agg.get("total_extra_pred", 0),
            "delta_missed_gt": agg.get("total_missed_gt", 0) - b_agg.get("total_missed_gt", 0),
            "delta_extra_pred": agg.get("total_extra_pred", 0) - b_agg.get("total_extra_pred", 0),
            "recovered_per_extra": round(
                max(b_agg.get("total_missed_gt", 0) - agg.get("total_missed_gt", 0), 0)
                / max(agg.get("total_extra_pred", 0) - b_agg.get("total_extra_pred", 0), 1),
                3,
            ),
        }
        results.append(row)
        print(json.dumps(row, indent=2))

    out_path = args.out_dir.resolve() / "isolation_summary.json"
    out_path.write_text(json.dumps({
        "baseline_aggregate": b_agg,
        "profiles": results,
    }, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")

    ranked = sorted(results, key=lambda r: (-r["recovered_per_extra"], r["delta_extra_pred"]))
    print("\nRanked by recovered_per_extra (higher = better ROI):")
    for r in ranked:
        print(
            f"  {r['profile']:20s}  missed {r['delta_missed_gt']:+4d}  "
            f"extra {r['delta_extra_pred']:+4d}  ROI {r['recovered_per_extra']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
