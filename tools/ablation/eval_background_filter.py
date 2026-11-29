#!/usr/bin/env python3
"""Evaluate background filter on 50 / 100 / 500 images."""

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
from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.image_runner import answer_questions, enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.rerun_background_filter import apply_background_filter_to_folder
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.benchmark.report import aggregate_summary, build_result_records
from graphspar3d.benchmark.node_recall import compute_node_recall


def _prepare(source: Path, target: Path, images: List[str], force: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for fn in images:
        src = source / image_folder_name(fn)
        dst = target / image_folder_name(fn)
        if dst.exists() and not force:
            continue
        if dst.exists():
            shutil.rmtree(dst)
        if src.is_dir():
            shutil.copytree(src, dst)


def _grade(eval_dir: Path, by_image: dict, images: List[str]) -> dict:
    rows = []
    for fn in images:
        folder = eval_dir / image_folder_name(fn)
        sg = folder / "05_scene_graph" / "scene_graph.json"
        if not sg.is_file():
            sg = folder / "scene_graph.json"
        if not sg.is_file():
            continue
        graph = enrich_graph(json.loads(sg.read_text(encoding="utf-8")), probabilistic=False)
        qs = by_image.get(fn, [])
        if not qs:
            continue
        preds = answer_questions(graph, qs, log_questions=False)
        for p, q in zip(preds, qs):
            p["ground_truth"] = q.get("answer")
            p["correct"] = answers_match(p.get("prediction", ""), str(q.get("answer", "")))
        rows.extend(build_result_records(folder.name, str(folder / "image.png"), preds, has_ground_truth=True))
    return aggregate_summary(rows)


def _filter_stats(eval_dir: Path, images: List[str]) -> dict:
    removed = before = after = 0
    for fn in images:
        rep_path = eval_dir / image_folder_name(fn) / "04_object_registry" / "background_filter_report.json"
        if not rep_path.is_file():
            continue
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        before += int(rep.get("nodes_before", 0))
        after += int(rep.get("nodes_after", 0))
        removed += int(rep.get("removed_count", 0))
    return {
        "total_nodes_before": before,
        "total_nodes_after": after,
        "total_removed": removed,
    }


def evaluate_subset(
    source: Path,
    out_dir: Path,
    cfg: dict,
    images: List[str],
    by_image: dict,
    config_dir: Path,
    force: bool,
) -> dict:
    _prepare(source, out_dir, images, force)
    for fn in images:
        folder = out_dir / image_folder_name(fn)
        if folder.is_dir():
            apply_background_filter_to_folder(folder, cfg, config_dir=config_dir)

    grade = _grade(out_dir, by_image, images)
    recall = compute_node_recall(out_dir, "clevr", "val", cfg)
    filt = _filter_stats(out_dir, images)
    return {
        "num_images": len(images),
        "benchmark_accuracy": grade.get("accuracy"),
        "spatial_accuracy": grade.get("spatial_accuracy"),
        "dedup": filt,
        "object_recall": recall.get("aggregate", {}).get("object_recall"),
        "over_detection_rate": recall.get("aggregate", {}).get("over_detection_rate"),
        "object_precision": recall.get("aggregate", {}).get("object_precision"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--source_eval_dir", type=Path, default=PROJECT_ROOT / "outputs" / "clevr_spatialocc_10k" / "full")
    parser.add_argument("--output_base", type=Path, default=PROJECT_ROOT / "outputs" / "background_filter_eval")
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 500])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    if (PROJECT_ROOT / "outputs" / "background_filter_tuning" / "background_filter_tuning.json").is_file():
        tuned = json.loads(
            (PROJECT_ROOT / "outputs" / "background_filter_tuning" / "background_filter_tuning.json").read_text(encoding="utf-8")
        )
        cfg.setdefault("background_filter", {}).update(tuned.get("recommended_config", {}))

    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    all_images = sorted(by_image.keys())
    source = args.source_eval_dir.resolve()
    out_base = args.output_base.resolve()
    out_base.mkdir(parents=True, exist_ok=True)
    config_dir = PROJECT_ROOT / "configs"

    baseline_recall = compute_node_recall(source, "clevr", "val", cfg)
    baseline_grade = _grade(source, by_image, all_images)

    report = {
        "baseline": {
            "benchmark_accuracy": baseline_grade.get("accuracy"),
            "spatial_accuracy": baseline_grade.get("spatial_accuracy"),
            "object_recall": baseline_recall.get("aggregate", {}).get("object_recall"),
            "over_detection_rate": baseline_recall.get("aggregate", {}).get("over_detection_rate"),
        },
        "background_filter_config": cfg.get("background_filter", {}),
        "subsets": {},
    }

    for n in args.sizes:
        n_eff = min(n, len(all_images))
        subset = all_images[:n_eff]
        tag = f"n{n_eff}"
        out_dir = out_base / tag
        print(f"\n=== Evaluating background filter on {n_eff} images ===")
        result = evaluate_subset(source, out_dir, cfg, subset, by_image, config_dir, args.force)
        base_acc = report["baseline"]["benchmark_accuracy"] or 0
        result["accuracy_delta_pp"] = round(((result["benchmark_accuracy"] or 0) - base_acc) * 100, 2)
        report["subsets"][tag] = result
        print(
            f"  acc={result['benchmark_accuracy']} delta={result['accuracy_delta_pp']:+.2f}pp "
            f"removed={result['dedup']['total_removed']} recall={result['object_recall']}"
        )

    out_json = out_base / "background_filter_eval.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_md(report, out_base / "background_filter_eval.md")
    print(f"\nReport: {out_json}")
    return 0


def _write_md(report: dict, path: Path) -> None:
    base = report.get("baseline", {})
    lines = [
        "# Background Filter Evaluation",
        "",
        f"**Baseline accuracy:** {base.get('benchmark_accuracy')} (spatial {base.get('spatial_accuracy')})",
        "",
        "| Subset | Accuracy | Δ pp | Removed | Object Recall | Over-det |",
        "|--------|--------:|-----:|--------:|--------------:|---------:|",
    ]
    for tag, r in report.get("subsets", {}).items():
        lines.append(
            f"| {tag} | {r.get('benchmark_accuracy')} | {r.get('accuracy_delta_pp'):+.2f} | "
            f"{r.get('dedup', {}).get('total_removed')} | {r.get('object_recall')} | {r.get('over_detection_rate')} |"
        )
    lines.extend([
        "",
        f"Oracle ceiling (counterfactual): **87.56%** (+6.73 pp)",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
