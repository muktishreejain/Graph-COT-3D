#!/usr/bin/env python3
"""Counterfactual suppression study: remove background / full-object FPs and re-grade."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.analysis.full_object_fp_analysis import classify_extra_nodes_by_image, run_suppression_scenario
from graphspar3d.benchmark.image_runner import answer_questions, enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.report import aggregate_summary, build_result_records
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.node_recall import compute_node_recall


def _grade_eval_dir(
    eval_dir: Path,
    by_image: Dict[str, List[dict]],
    image_filenames: List[str],
) -> dict:
    all_results: List[dict] = []
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue
        scene_graph = enrich_graph(json.loads(sg_path.read_text(encoding="utf-8")), probabilistic=False)
        questions = by_image.get(image_fn, [])
        if not questions:
            continue
        predictions = answer_questions(scene_graph, questions, log_questions=False)
        for p, q in zip(predictions, questions):
            p["ground_truth"] = q.get("answer")
            p["correct"] = answers_match(p.get("prediction", ""), str(q.get("answer", "")))
            p["category"] = q.get("category")
            p["qid"] = q.get("qid")
        all_results.extend(
            build_result_records(folder.name, str(folder / "image.png"), predictions, has_ground_truth=True)
        )
    return aggregate_summary(all_results)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--source_eval_dir", type=Path, default=PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full")
    parser.add_argument("--output_base", type=Path, default=PROJECT_ROOT / "outputs" / "counterfactual_suppression")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    config_dir = PROJECT_ROOT / "configs"
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    image_filenames = sorted(by_image.keys())
    scenes = json.loads(resolve_paths("clevr", "val", cfg)[2].read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    source = args.source_eval_dir.resolve()
    out_base = args.output_base.resolve()
    out_base.mkdir(parents=True, exist_ok=True)

    remove_by_image = classify_extra_nodes_by_image(source, scenes_by_index, image_filenames)

    scenarios = {
        "A_remove_background_fragments": {"background_fragment"},
        "B_remove_full_object_fps": {"full_object_false_positive"},
        "C_remove_both": {"background_fragment", "full_object_false_positive"},
    }

    baseline_grade = _grade_eval_dir(source, by_image, image_filenames)
    baseline_recall = compute_node_recall(source, "clevr", "val", cfg)

    report = {
        "baseline": {
            "benchmark_accuracy": baseline_grade.get("accuracy"),
            "spatial_accuracy": baseline_grade.get("spatial_accuracy"),
            "correct": baseline_grade.get("correct"),
            "total_graded": baseline_grade.get("num_graded"),
            "object_recall": baseline_recall.get("aggregate", {}).get("object_recall"),
            "over_detection_rate": baseline_recall.get("aggregate", {}).get("over_detection_rate"),
        },
        "scenarios": {},
    }

    for tag, cats in scenarios.items():
        print(f"\n=== {tag} ===")
        target = out_base / tag
        if target.exists() and args.force:
            shutil.rmtree(target)
        meta = run_suppression_scenario(
            source, target, image_filenames, remove_by_image, cats, cfg,
            config_dir=config_dir, force=args.force,
        )
        grade = _grade_eval_dir(target, by_image, image_filenames)
        recall = compute_node_recall(target, "clevr", "val", cfg)
        delta = (grade.get("accuracy") or 0) - (baseline_grade.get("accuracy") or 0)
        report["scenarios"][tag] = {
            **meta,
            "benchmark_accuracy": grade.get("accuracy"),
            "spatial_accuracy": grade.get("spatial_accuracy"),
            "correct": grade.get("correct"),
            "total_graded": grade.get("num_graded"),
            "accuracy_delta_vs_baseline": round(delta, 4),
            "accuracy_delta_pp": round(delta * 100, 2),
            "object_recall": recall.get("aggregate", {}).get("object_recall"),
            "over_detection_rate": recall.get("aggregate", {}).get("over_detection_rate"),
            "eval_dir": str(target),
        }
        print(
            f"  removed={meta['total_nodes_removed']} accuracy={grade.get('accuracy')} "
            f"delta={delta:+.4f} ({delta*100:+.2f} pp)"
        )

    out_json = out_base / "counterfactual_suppression.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Counterfactual Suppression Study",
        "",
        "Oracle removal of classified extra nodes (upper bound before new filters).",
        "",
        f"**Baseline accuracy:** {report['baseline']['benchmark_accuracy']} "
        f"(spatial {report['baseline']['spatial_accuracy']})",
        "",
        "| Scenario | Removed | Accuracy | Δ vs Baseline | Spatial Acc | Over-det Rate |",
        "|----------|--------:|---------:|--------------:|------------:|--------------:|",
    ]
    for tag, s in report["scenarios"].items():
        lines.append(
            f"| {tag} | {s['total_nodes_removed']} | {s['benchmark_accuracy']} | "
            f"{s['accuracy_delta_pp']:+.2f} pp | {s['spatial_accuracy']} | {s['over_detection_rate']} |"
        )
    (out_base / "counterfactual_suppression.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
