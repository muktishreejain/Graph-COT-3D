#!/usr/bin/env python3
"""
Quantify perception ceiling: GT-graph vs predicted-graph vs eval results.

Separates edge-construction correctness from attribute/perception errors.
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir, resolve_eval_questions_path
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.report import OCCLUSION_CATEGORIES, SPATIAL_CATEGORIES
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.symgrap.spatial_program import execute_spatial_program


def _run_program(graph: dict, program: List[dict]) -> str:
    out = execute_spatial_program(graph, program)
    if isinstance(out, (set, list)):
        from graphspar3d.core.scene_graph_io import build_node_index
        from graphspar3d.symgrap.spatial_program import _format_labels
        idx = build_node_index(graph)
        return _format_labels(set(out), idx)
    if isinstance(out, bool):
        return "yes" if out else "no"
    return str(out)


def compute_spatial_ceiling(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
) -> dict:
    spatial_path = resolve_eval_questions_path(
        cfg, eval_dir=eval_dir, questions_override=questions_path,
    )
    questions, _, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]

    by_image: Dict[str, List[dict]] = {}
    for q in questions:
        by_image.setdefault(q["image_filename"], []).append(q)

    gt_ok = pred_graph_ok = pipeline_ok = 0
    total = 0
    by_category: Dict[str, Dict[str, int]] = defaultdict(lambda: {"gt_ok": 0, "total": 0})

    for image_fn, qs in sorted(by_image.items()):
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        pred_graph = json.loads(sg_path.read_text(encoding="utf-8")) if sg_path.exists() else None
        scene = scenes[qs[0]["image_index"]]
        gt_graph = build_gt_scene_graph(scene, include_occlusion=True)

        preds_path = folder / "09_answer" / "predictions.json"
        if not preds_path.is_file():
            preds_path = folder / "predictions.json"
        pipeline_preds = {}
        if preds_path.exists():
            for p in json.loads(preds_path.read_text(encoding="utf-8")).get("predictions", []):
                pipeline_preds[p.get("qid")] = p.get("prediction", "")

        for q in qs:
            if not q.get("program"):
                continue
            total += 1
            cat = q.get("category", "unknown")
            gt_ans = str(q["answer"])
            gt_pred = _run_program(gt_graph, q["program"])
            gt_match = answers_match(gt_pred, gt_ans)
            if gt_match:
                gt_ok += 1
            by_category[cat]["total"] += 1
            if gt_match:
                by_category[cat]["gt_ok"] += 1

            if pred_graph is None:
                continue
            graph_pred = _run_program(pred_graph, q["program"])
            if answers_match(graph_pred, gt_ans):
                pred_graph_ok += 1

            pipe_pred = pipeline_preds.get(q.get("qid"), "")
            if answers_match(pipe_pred, gt_ans):
                pipeline_ok += 1

    spatial_cats = set(SPATIAL_CATEGORIES)
    occ_cats = set(OCCLUSION_CATEGORIES)
    gt_spatial_ok = sum(v["gt_ok"] for k, v in by_category.items() if k in spatial_cats)
    gt_spatial_total = sum(v["total"] for k, v in by_category.items() if k in spatial_cats)
    gt_occ_ok = sum(v["gt_ok"] for k, v in by_category.items() if k in occ_cats)
    gt_occ_total = sum(v["total"] for k, v in by_category.items() if k in occ_cats)

    return {
        "eval_dir": str(eval_dir),
        "total_spatial_program_questions": total,
        "gt_graph_accuracy": round(gt_ok / max(total, 1), 4),
        "gt_graph_ceiling": round(gt_ok / max(total, 1), 4),
        "gt_graph_spatial_accuracy": round(gt_spatial_ok / max(gt_spatial_total, 1), 4),
        "gt_graph_occlusion_accuracy": round(gt_occ_ok / max(gt_occ_total, 1), 4),
        "predicted_graph_accuracy": round(pred_graph_ok / max(total, 1), 4),
        "pipeline_reported_accuracy": round(pipeline_ok / max(total, 1), 4),
        "perception_gap": round((gt_ok - pred_graph_ok) / max(total, 1), 4),
        "edge_construction_gap": round((pred_graph_ok - pipeline_ok) / max(total, 1), 4),
        "gt_accuracy_by_category": {
            cat: {
                "accuracy": round(v["gt_ok"] / max(v["total"], 1), 4),
                "correct": v["gt_ok"],
                "total": v["total"],
            }
            for cat, v in sorted(by_category.items())
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", type=Path, default=None)
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default="densefix")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--questions", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_dir = args.eval_dir or resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag)
    report = compute_spatial_ceiling(
        eval_dir.resolve(), args.dataset, args.split, cfg,
        questions_path=args.questions,
    )
    out_path = eval_dir / "spatial_ceiling.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["gt_graph_ceiling"] < 0.95:
        print(
            f"\nSTOP: GT-graph ceiling {report['gt_graph_ceiling']:.4f} < 0.95 — "
            "see gt_accuracy_by_category for failing types.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
