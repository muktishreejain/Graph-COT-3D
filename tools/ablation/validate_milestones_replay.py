#!/usr/bin/env python3
"""Replay post-perception filters on eval artifacts and grade previously-failed questions."""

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
from graphspar3d.benchmark.rerun_post_perception_filters import apply_post_perception_filters_to_folder
from graphspar3d.benchmark.report import aggregate_summary, build_result_records
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "background_filter_eval" / "n500")
    parser.add_argument("--out_dir", type=Path,
                        default=PROJECT_ROOT / "outputs" / "milestones_m2_m5_eval" / "n500")
    parser.add_argument("--config", type=Path,
                        default=PROJECT_ROOT / "configs" / "clevr_spatialocc_10k.yaml")
    parser.add_argument("--failure_json", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, "clevr", "val")
    images = sorted(by_image.keys())
    if args.limit > 0:
        images = images[: args.limit]

    source = args.source_dir.resolve()
    out = args.out_dir.resolve()
    fail_path = args.failure_json or (source / "failure_analysis" / "failure_analysis.json")
    failed_qids = set()
    baseline_acc = None
    if fail_path.is_file():
        fail_data = json.loads(fail_path.read_text(encoding="utf-8"))
        failed_qids = {f["qid"] for f in fail_data.get("failed_questions", []) if f.get("qid")}
        baseline_acc = fail_data.get("summary", {}).get("overall_accuracy")

    available = [
        fn for fn in images
        if (source / image_folder_name(fn) / "03_geometry" / "objects_3d.json").is_file()
    ]
    print(f"Preparing {len(available)} images (of {len(images)}) -> {out}")
    _prepare(source, out, available, args.force)

    config_dir = PROJECT_ROOT / "configs"
    total_bg = total_pf = 0
    processed = 0
    for i, fn in enumerate(available):
        folder = out / image_folder_name(fn)
        if not (folder / "03_geometry" / "objects_3d.json").is_file():
            continue
        rep = apply_post_perception_filters_to_folder(folder, cfg, config_dir=config_dir)
        total_bg += rep.get("background_filter", {}).get("removed_count", 0)
        total_pf += rep.get("phantom_filter", {}).get("removed_count", 0)
        processed += 1
        if processed % 50 == 0 or processed == len(available):
            print(f"  [{processed}/{len(available)}] bg_removed={total_bg} phantom_removed={total_pf}")

    graded = _grade(out, by_image, available)
    recall = compute_node_recall(out, "clevr", "val", cfg)

    flipped = {"fixed": 0, "broken": 0, "still_wrong": 0}
    if failed_qids:
        for fn in available:
            folder = out / image_folder_name(fn)
            sg = folder / "05_scene_graph" / "scene_graph.json"
            if not sg.is_file():
                sg = folder / "scene_graph.json"
            if not sg.is_file():
                continue
            graph = enrich_graph(json.loads(sg.read_text(encoding="utf-8")), probabilistic=False)
            for q in by_image.get(fn, []):
                qid = q.get("qid")
                if qid not in failed_qids:
                    continue
                pred = answer_questions(graph, [q], log_questions=False)[0]
                ok = answers_match(pred.get("prediction", ""), str(q.get("answer", "")))
                if ok:
                    flipped["fixed"] += 1
                else:
                    flipped["still_wrong"] += 1

    report = {
        "source_dir": str(source),
        "out_dir": str(out),
        "baseline_accuracy": baseline_acc,
        "new_accuracy": graded.get("accuracy"),
        "accuracy_delta_pp": round(
            (graded.get("accuracy", 0) - (baseline_acc or 0)) * 100, 3,
        ) if graded.get("accuracy") is not None and baseline_acc is not None else None,
        "node_recall": recall.get("aggregate", {}),
        "filters": {"background_removed": total_bg, "phantom_removed": total_pf},
        "prior_failures": {"count": len(failed_qids), **flipped},
    }
    out_report = out / "milestone_validation.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "clevr_results.json").write_text(json.dumps(graded, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Report: {out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
