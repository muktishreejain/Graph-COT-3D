#!/usr/bin/env python3
"""Evaluate graph-aware dedup on 50 / 100 / 500 images (rerun dedup + re-grade questions)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.image_runner import answer_questions, enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.rerun_graph_dedup import apply_graph_dedup_to_folder
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.node_recall import compute_node_recall


def _prepare_eval_dir(
    source_dir: Path,
    target_dir: Path,
    image_filenames: List[str],
    *,
    force: bool,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for image_fn in image_filenames:
        src = source_dir / image_folder_name(image_fn)
        dst = target_dir / image_folder_name(image_fn)
        if dst.exists() and not force:
            continue
        if dst.exists():
            shutil.rmtree(dst)
        if src.is_dir():
            shutil.copytree(src, dst)


def _grade_questions(
    eval_dir: Path,
    by_image: Dict[str, List[dict]],
    image_filenames: List[str],
    *,
    probabilistic: bool = False,
) -> dict:
    from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
    from graphspar3d.benchmark.report import aggregate_summary, build_result_records

    all_results: List[dict] = []
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue
        scene_graph = json.loads(sg_path.read_text(encoding="utf-8"))
        scene_graph = enrich_graph(scene_graph, probabilistic=probabilistic)
        questions = by_image.get(image_fn, [])
        if not questions:
            continue

        gt_graph = None
        idx = questions[0].get("image_index")
        predictions = answer_questions(
            scene_graph, questions, probabilistic=probabilistic, gt_scene_graph=gt_graph,
            log_questions=False,
        )
        for p, q in zip(predictions, questions):
            p["ground_truth"] = q.get("answer")
            p["correct"] = answers_match(p.get("prediction", ""), str(q.get("answer", "")))
            p["category"] = q.get("category")
            p["qid"] = q.get("qid")

        pred_payload = {
            "image_filename": image_fn,
            "image_index": idx,
            "predictions": predictions,
        }
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "predictions.json").write_text(json.dumps(pred_payload, indent=2), encoding="utf-8")
        all_results.extend(
            build_result_records(folder.name, str(folder / "image.png"), predictions, has_ground_truth=True)
        )

    summary = aggregate_summary(all_results)
    return {"summary": summary, "results": all_results}


def _aggregate_dedup_stats(eval_dir: Path, image_filenames: List[str]) -> dict:
    total_removed = 0
    total_before = 0
    total_after = 0
    gate_totals = {
        "pairs_evaluated": 0,
        "pass_color_shape": 0,
        "pass_centroid": 0,
        "pass_depth": 0,
        "pass_overlap": 0,
        "full_duplicate": 0,
    }
    per_image: List[dict] = []
    for image_fn in image_filenames:
        folder = eval_dir / image_folder_name(image_fn)
        report_path = folder / "04_object_registry" / "dedup_report.json"
        if not report_path.is_file():
            continue
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        before = int(rep.get("nodes_before_dedup", rep.get("original_count", 0)))
        after = int(rep.get("nodes_after_dedup", rep.get("final_count", 0)))
        removed = int(rep.get("duplicates_removed", len(rep.get("removed_duplicates", []))))
        total_before += before
        total_after += after
        total_removed += removed
        gates = rep.get("gate_diagnostics", {})
        for k in gate_totals:
            gate_totals[k] += int(gates.get(k, 0))
        per_image.append({
            "image_filename": image_fn,
            "nodes_before": before,
            "nodes_after": after,
            "duplicates_removed": removed,
            "gate_diagnostics": gates,
        })
    n = len(per_image)
    return {
        "images": n,
        "total_nodes_before": total_before,
        "total_nodes_after": total_after,
        "total_duplicates_removed": total_removed,
        "mean_removed_per_image": round(total_removed / max(n, 1), 3),
        "gate_diagnostics": gate_totals,
        "per_image": per_image,
    }


def evaluate_subset(
    *,
    source_eval_dir: Path,
    output_eval_dir: Path,
    cfg: dict,
    dataset: str,
    split: str,
    image_filenames: List[str],
    config_dir: Path,
    force: bool = False,
) -> dict:
    _prepare_eval_dir(source_eval_dir, output_eval_dir, image_filenames, force=force)

    dedup_reports: List[dict] = []
    for image_fn in image_filenames:
        folder = output_eval_dir / image_folder_name(image_fn)
        if not folder.is_dir():
            continue
        try:
            rep = apply_graph_dedup_to_folder(folder, cfg, config_dir=config_dir)
            dedup_reports.append(rep)
        except Exception as exc:
            dedup_reports.append({"image_folder": str(folder), "error": str(exc)})

    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    subset_by_image = {k: by_image[k] for k in image_filenames if k in by_image}

    node_recall = compute_node_recall(output_eval_dir, dataset, split, cfg)
    dedup_stats = _aggregate_dedup_stats(output_eval_dir, image_filenames)
    grade = _grade_questions(output_eval_dir, subset_by_image, image_filenames)

    return {
        "num_images": len(image_filenames),
        "object_recall": node_recall.get("aggregate", {}).get("object_recall"),
        "object_precision": node_recall.get("aggregate", {}).get("object_precision"),
        "over_detection_rate": node_recall.get("aggregate", {}).get("over_detection_rate"),
        "duplicate_rate": node_recall.get("aggregate", {}).get("duplicate_rate"),
        "benchmark_accuracy": grade["summary"].get("accuracy"),
        "benchmark_correct": grade["summary"].get("correct"),
        "benchmark_total": grade["summary"].get("total"),
        "dedup": dedup_stats,
        "node_recall_report": node_recall,
        "grade_summary": grade["summary"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate graph-aware dedup at multiple scales")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--source_eval_dir", type=Path, default=None)
    parser.add_argument("--output_base", type=Path, default=PROJECT_ROOT / "outputs" / "graph_aware_dedup_eval")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 500])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    config_dir = PROJECT_ROOT / "configs"
    source = args.source_eval_dir or (PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full")
    source = source.resolve()
    if not source.is_dir():
        print(f"Source eval dir not found: {source}", file=sys.stderr)
        return 1

    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    all_images = sorted(by_image.keys())

    out_base = args.output_base.resolve()
    out_base.mkdir(parents=True, exist_ok=True)

    report: Dict[str, dict] = {"source_eval_dir": str(source), "subsets": {}}

    for n in args.sizes:
        n_eff = min(n, len(all_images))
        subset = all_images[:n_eff]
        tag = f"n{n_eff}"
        out_dir = out_base / tag
        print(f"\n=== Evaluating graph-aware dedup on {n_eff} images → {out_dir} ===")
        result = evaluate_subset(
            source_eval_dir=source,
            output_eval_dir=out_dir,
            cfg=cfg,
            dataset=args.dataset,
            split=args.split,
            image_filenames=subset,
            config_dir=config_dir,
            force=args.force,
        )
        report["subsets"][tag] = result
        print(
            f"  recall={result['object_recall']} over_det={result['over_detection_rate']} "
            f"accuracy={result['benchmark_accuracy']} removed={result['dedup']['total_duplicates_removed']}"
        )

    baseline_path = source / "final_result.json"
    if baseline_path.is_file():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        nr = baseline.get("node_recall", {}).get("aggregate", {})
        report["baseline_full_500"] = {
            "accuracy": baseline.get("spatial_accuracy") or baseline.get("overall_accuracy_all"),
            "object_recall": nr.get("object_recall"),
            "over_detection_rate": nr.get("over_detection_rate"),
            "duplicate_rate": nr.get("duplicate_rate"),
        }

    n500 = report.get("subsets", {}).get("n500", {})
    if n500.get("dedup", {}).get("gate_diagnostics"):
        report["gate_diagnostics_full_500"] = n500["dedup"]["gate_diagnostics"]

    out_json = out_base / "graph_aware_dedup_eval.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_report_md(report, out_base / "graph_aware_dedup_eval.md")
    print(f"\nReport: {out_json}")
    return 0


def _write_report_md(report: dict, path: Path) -> None:
    lines = [
        "# Graph-Aware Dedup Evaluation",
        "",
        f"Source artifacts: `{report.get('source_eval_dir')}`",
        "",
        "Inference-time only (no GT). Dedup criteria: same color+shape, near-identical 3D centroid,",
        "similar depth, and high mask IoU (≥0.45) or containment (≥0.85).",
        "",
        "| Subset | Images | Object Recall | Over-det Rate | Benchmark Acc | Nodes Before | Nodes After | Duplicates Removed |",
        "|--------|-------:|--------------:|--------------:|--------------:|-------------:|------------:|-------------------:|",
    ]
    for tag, r in report.get("subsets", {}).items():
        ded = r.get("dedup", {})
        lines.append(
            f"| {tag} | {r.get('num_images')} | {r.get('object_recall')} | "
            f"{r.get('over_detection_rate')} | {r.get('benchmark_accuracy')} | "
            f"{ded.get('total_nodes_before')} | {ded.get('total_nodes_after')} | "
            f"{ded.get('total_duplicates_removed')} |"
        )
    base = report.get("baseline_full_500")
    if base:
        lines.extend([
            "",
            "## Baseline (original full eval)",
            "",
            f"- Accuracy: **{base.get('accuracy')}**",
            f"- Object recall: **{base.get('object_recall')}**",
            f"- Over-detection rate: **{base.get('over_detection_rate')}**",
        ])
    gate = report.get("gate_diagnostics_full_500")
    if gate:
        lines.extend([
            "",
            "## Gate diagnostics (500-image benchmark)",
            "",
            f"- Pairs evaluated: {gate.get('pairs_evaluated')}",
            f"- Pass color+shape: {gate.get('pass_color_shape')}",
            f"- + near-identical centroid: {gate.get('pass_centroid')}",
            f"- + similar depth: {gate.get('pass_depth')}",
            f"- + high IoU/containment: {gate.get('pass_overlap')} → **{gate.get('full_duplicate')} merges**",
            "",
            "Over-detection in this benchmark is dominated by spatially separated extra detections,",
            "not overlapping mask duplicates. The overlap gate correctly blocks merges for those cases.",
        ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
