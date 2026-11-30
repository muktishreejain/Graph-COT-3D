#!/usr/bin/env python3
"""Validate two-pass occlusion-aware association (strategy D) vs baseline bbox matching."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.mask_proposal_eval import compute_mask_proposal_recall
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.node_recall import compute_node_recall


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500" / "association_strategy_d_validation",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    image_filenames = sorted(by_image.keys())[:500]
    scenes = {
        s["image_index"]: s
        for s in json.loads(resolve_paths("clevr", "val", cfg)[2].read_text())["scenes"]
    }

    eval_dir = args.eval_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    before_mask = compute_mask_proposal_recall(
        eval_dir, scenes, image_filenames, use_two_pass_association=False,
    )
    after_mask = compute_mask_proposal_recall(
        eval_dir, scenes, image_filenames, use_two_pass_association=True,
    )
    before_node = compute_node_recall(
        eval_dir, "clevr", "val", cfg, use_two_pass_association=False,
    )
    after_node = compute_node_recall(
        eval_dir, "clevr", "val", cfg, use_two_pass_association=True,
    )

    def _row(label: str, agg: dict) -> dict:
        return {
            "label": label,
            "object_recall": agg.get("object_recall"),
            "object_precision": agg.get("object_precision"),
            "missed_gt": agg.get("total_missed_gt") or agg.get("total_false_negatives"),
            "extra_objects": agg.get("total_extra_pred") or agg.get("total_false_positives"),
        }

    before = _row("before_bbox_centroid", before_mask["aggregate"])
    after = _row("after_two_pass_strategy_d", after_mask["aggregate"])
    before["source"] = "mask_proposal_eval"
    after["source"] = "mask_proposal_eval"

    node_before = _row("before_bbox_centroid_scene_graph", before_node["aggregate"])
    node_after = _row("after_two_pass_strategy_d_scene_graph", after_node["aggregate"])

    recall_delta_pp = round((after["object_recall"] - before["object_recall"]) * 100, 2)
    precision_delta_pp = round((after["object_precision"] - before["object_precision"]) * 100, 2)

    report = {
        "eval_dir": str(eval_dir),
        "num_images": len(image_filenames),
        "mask_proposal": {"before": before, "after": after},
        "scene_graph_node_recall": {"before": node_before, "after": node_after},
        "delta_pp": {
            "recall": recall_delta_pp,
            "precision": precision_delta_pp,
            "missed_gt_recovered": before["missed_gt"] - after["missed_gt"],
            "extra_objects_delta": after["extra_objects"] - before["extra_objects"],
        },
        "success_criteria": {
            "recall_gt_98pct": after["object_recall"] > 0.98,
            "precision_gt_96pct": after["object_precision"] > 0.965,
            "recall_improvement_gt_1_5pp": recall_delta_pp > 1.5,
            "precision_improvement_gt_1_5pp": precision_delta_pp > 1.5,
            "missed_gt_near_50": after["missed_gt"] <= 55,
            "no_overdet_increase": after["extra_objects"] <= before["extra_objects"],
        },
    }

    md = [
        "# Association Strategy D Validation (two-pass)",
        "",
        "## Mask proposal eval (01_masks)",
        "",
        "| | Recall | Precision | Missed GT | Extra objects |",
        "|--|-------:|----------:|----------:|--------------:|",
        f"| Before (bbox centroid) | {before['object_recall']:.2%} | {before['object_precision']:.2%} | "
        f"{before['missed_gt']} | {before['extra_objects']} |",
        f"| After (two-pass D) | {after['object_recall']:.2%} | {after['object_precision']:.2%} | "
        f"{after['missed_gt']} | {after['extra_objects']} |",
        "",
        f"**Δ recall:** {recall_delta_pp:+.2f} pp | **Δ precision:** {precision_delta_pp:+.2f} pp | "
        f"**Recovered missed GT:** {report['delta_pp']['missed_gt_recovered']}",
        "",
        "## Scene graph node recall (matching metric only)",
        "",
        f"| Before | {node_before['object_recall']:.2%} | {node_before['object_precision']:.2%} | "
        f"{node_before['missed_gt']} | {node_before['extra_objects']} |",
        f"| After | {node_after['object_recall']:.2%} | {node_after['object_precision']:.2%} | "
        f"{node_after['missed_gt']} | {node_after['extra_objects']} |",
        "",
        "## Success criteria",
        "",
    ]
    for k, v in report["success_criteria"].items():
        md.append(f"- `{k}`: **{'PASS' if v else 'FAIL'}**")

    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "validation_report.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"\nReport: {out_dir / 'validation_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
