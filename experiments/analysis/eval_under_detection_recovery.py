#!/usr/bin/env python3
"""Evaluate under-detection recovery: mask recall, graph recall, over-detection."""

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


def _load_scenes(cfg: dict) -> dict:
    _, _, scenes_path = resolve_paths("clevr", "val", cfg)
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    return {s["image_index"]: s for s in scenes}


def _write_report(path: Path, baseline: dict, post: dict, label: str) -> None:
    b_agg = baseline.get("aggregate", baseline)
    p_agg = post.get("aggregate", post)
    lines = [
        f"# Under-Detection Recovery Eval — {label}",
        "",
        "## Mask Proposal (Stage 01)",
        "",
        f"| Metric | Baseline | Post-recovery | Delta |",
        f"|--------|----------:|--------------:|------:|",
    ]
    for key in ("object_recall", "object_precision", "over_detection_rate", "under_detection_rate"):
        bv = b_agg.get(key, 0)
        pv = p_agg.get(key, 0)
        delta = pv - bv
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {key} | {bv:.2%} | {pv:.2%} | {sign}{delta:.2%} |")

    if "total_missed_gt" in b_agg:
        lines.extend([
            "",
            f"- Missed GT (baseline): **{b_agg.get('total_missed_gt', 0)}**",
            f"- Missed GT (post): **{p_agg.get('total_missed_gt', 0)}**",
            f"- Extra preds (baseline): **{b_agg.get('total_extra_pred', 0)}**",
            f"- Extra preds (post): **{p_agg.get('total_extra_pred', 0)}**",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--baseline_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500",
    )
    parser.add_argument("--post_dir", type=Path, default=None,
                        help="Eval dir after recovery config (optional)")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--out_dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    images = sorted(by_image.keys())
    scenes = _load_scenes(cfg)

    baseline_dir = args.baseline_dir.resolve()
    out_dir = (args.out_dir or baseline_dir / "under_detection_eval").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Computing baseline mask + graph recall ...")
    mask_baseline = compute_mask_proposal_recall(
        baseline_dir, scenes, images, stage="01_masks",
    )
    graph_baseline = compute_node_recall(baseline_dir, "clevr", "val", cfg)
    graph_baseline_post_bg = compute_mask_proposal_recall(
        baseline_dir, scenes, images, stage="05_scene_graph",
    )

    report = {
        "baseline_dir": str(baseline_dir),
        "config": str(args.config),
        "mask_proposal_baseline": mask_baseline,
        "scene_graph_baseline": graph_baseline.get("aggregate", {}),
        "scene_graph_node_recall": graph_baseline_post_bg.get("aggregate", {}),
    }

    if args.post_dir:
        post_dir = args.post_dir.resolve()
        print(f"Computing post-recovery recall from {post_dir} ...")
        mask_post = compute_mask_proposal_recall(post_dir, scenes, images, stage="01_masks")
        graph_post = compute_node_recall(post_dir, "clevr", "val", cfg)
        report["post_dir"] = str(post_dir)
        report["mask_proposal_post"] = mask_post
        report["scene_graph_post"] = graph_post.get("aggregate", {})
        _write_report(out_dir / "comparison.md", mask_baseline, mask_post, "mask proposal")

    out_json = out_dir / "under_detection_eval.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    mb = mask_baseline.get("aggregate", {})
    gb = graph_baseline.get("aggregate", {})
    print(f"Mask proposal recall: {mb.get('object_recall', 0):.2%}")
    print(f"Graph node recall:    {gb.get('object_recall', 0):.2%}")
    print(f"Missed GT (masks):    {mb.get('total_missed_gt', 0)}")
    print(f"Over-det rate (graph): {gb.get('over_detection_rate', 0):.2%}")
    print(f"Report: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
