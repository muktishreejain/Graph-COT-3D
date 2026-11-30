#!/usr/bin/env python3
"""Diagnose GT-graph ceiling failures by question category."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_spatial_questions_path
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.symgrap.spatial_program import execute_spatial_program


def _run_program(graph: dict, program: list) -> str:
    out = execute_spatial_program(graph, program)
    if isinstance(out, (set, list)):
        from graphspar3d.core.scene_graph_io import build_node_index
        from graphspar3d.symgrap.spatial_program import _format_labels
        idx = build_node_index(graph)
        return _format_labels(set(out), idx)
    if isinstance(out, bool):
        return "yes" if out else "no"
    return str(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    args = parser.parse_args()

    cfg = load_clevr_config(None)
    spatial_path = resolve_spatial_questions_path(cfg)
    questions, _, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}

    by_cat = defaultdict(lambda: {"ok": 0, "fail": 0, "examples": []})
    total_ok = 0
    total = 0

    for q in questions:
        if not q.get("program"):
            continue
        scene = scenes_by_index[q["image_index"]]
        graph_no_occ = build_gt_scene_graph(scene, include_occlusion=False)
        graph_with_occ = build_gt_scene_graph(scene, include_occlusion=True)
        gt_ans = str(q["answer"])
        cat = q.get("category", "unknown")

        for label, graph in (("spatial_only", graph_no_occ), ("with_occlusion", graph_with_occ)):
            pred = _run_program(graph, q["program"])
            ok = answers_match(pred, gt_ans)
            if label == "with_occlusion":
                total += 1
                key = cat
                if ok:
                    by_cat[key]["ok"] += 1
                    total_ok += 1
                else:
                    by_cat[key]["fail"] += 1
                    if len(by_cat[key]["examples"]) < 3:
                        by_cat[key]["examples"].append({
                            "qid": q.get("qid"),
                            "question": q["question"][:80],
                            "gold": gt_ans,
                            "pred": pred,
                        })

    print(f"GT graph accuracy (with occlusion edges): {total_ok}/{total} = {total_ok/max(total,1):.4f}")
    print("\nBy category:")
    for cat in sorted(by_cat.keys()):
        v = by_cat[cat]
        n = v["ok"] + v["fail"]
        acc = v["ok"] / max(n, 1)
        print(f"  {cat}: {acc:.4f} ({v['ok']}/{n})")
        for ex in v["examples"]:
            print(f"    FAIL qid={ex['qid']} gold={ex['gold']!r} pred={ex['pred']!r}")
            print(f"         {ex['question']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
