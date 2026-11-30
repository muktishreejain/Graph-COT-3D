#!/usr/bin/env python3
"""Verify occlusion edge direction on GT scene graphs before full eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.symgrap.spatial_program import execute_spatial_program


def _pred_xy(sg: dict) -> List[Tuple[str, float, float]]:
    out = []
    for n in sg.get("nodes", []):
        bb = n.get("bbox", [0, 0, 1, 1])
        cx = (float(bb[0]) + float(bb[2])) / 2.0
        cy = (float(bb[1]) + float(bb[3])) / 2.0
        out.append((n["id"], cx, cy))
    return out


def _gt_xy(objects: List[dict]) -> List[Tuple[int, float, float]]:
    return [(i, float(o["pixel_coords"][0]), float(o["pixel_coords"][1])) for i, o in enumerate(objects)]


def _match_gt_to_pred(
    pred: List[Tuple[str, float, float]],
    gt: List[Tuple[int, float, float]],
    max_dist: float = 28.0,
) -> Dict[int, str]:
    if not pred or not gt:
        return {}
    cost = np.full((len(pred), len(gt)), 1e6, dtype=np.float64)
    for i, (_, px, py) in enumerate(pred):
        for j, (_, gx, gy) in enumerate(gt):
            d = float(np.hypot(px - gx, py - gy))
            if d <= max_dist:
                cost[i, j] = d
    ri, cj = linear_sum_assignment(cost)
    mapping: Dict[int, str] = {}
    for i, j in zip(ri, cj):
        if cost[i, j] < 1e5:
            mapping[gt[j][0]] = pred[i][0]
    return mapping


def _has_occludes_edge(graph: dict, occluder: str, occluded: str) -> bool:
    for e in graph.get("edges", []):
        if e.get("relation") == "occluded_by" and e["source"] == occluded and e["target"] == occluder:
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify occlusion sign on GT + predicted graphs")
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument("--run_tag", default=None)
    parser.add_argument("--num_samples", type=int, default=5)
    args = parser.parse_args()

    cfg = load_clevr_config(None)
    spatial_path = resolve_spatial_questions_path(cfg)
    questions, _, _ = load_filtered_spatial_questions(spatial_path, args.dataset, args.split)
    occ_qs = [q for q in questions if str(q.get("category", "")).startswith("occlusion")]
    occ_qs = occ_qs[: args.num_samples]

    _, _, scenes_path = resolve_paths(args.dataset, args.split, cfg)
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    scenes_by_index = {s["image_index"]: s for s in scenes}
    eval_dir = resolve_eval_output_dir(cfg, args.dataset, args.split, args.run_tag) if args.run_tag else None

    print("=== Occlusion sign verification (smaller pixel z = nearer occluder) ===\n")
    sign_errors = edge_errors = pred_errors = checked = 0

    for q in occ_qs:
        idx = q["image_index"]
        scene = scenes_by_index[idx]
        print(f"Q: {q['question'][:70]}...")
        print(f"   gold={q['answer']!r} category={q['category']}")

        gt_graph = build_gt_scene_graph(scene, include_occlusion=True)
        gt_pred = execute_spatial_program(gt_graph, q["program"])
        if q["category"] == "occlusion_presence":
            gt_cmp = "yes" if gt_pred else "no"
        else:
            gt_cmp = str(gt_pred)
        gt_ok = str(q["answer"]).lower() == str(gt_cmp).lower()
        print(f"   GT graph program pred={gt_cmp!r} [{'PASS' if gt_ok else 'FAIL'}]")

        for src, rel, tgt in q.get("evidence_edges", []):
            if rel != "occludes":
                continue
            checked += 1
            za = float(scene["objects"][src]["pixel_coords"][2])
            zb = float(scene["objects"][tgt]["pixel_coords"][2])
            sign_ok = za < zb
            has_edge = _has_occludes_edge(gt_graph, f"obj_{src:02d}", f"obj_{tgt:02d}")
            print(f"   evidence {src} occludes {tgt}: z {za:.2f}<{zb:.2f}? {sign_ok} edge={has_edge}")
            if not sign_ok:
                sign_errors += 1
                print("   STOP: depth sign inverted in evidence")
            elif not has_edge:
                edge_errors += 1

        if eval_dir and eval_dir.is_dir():
            folder = eval_dir / image_folder_name(q["image_filename"])
            sg_path = folder / "05_scene_graph" / "scene_graph.json"
            if sg_path.is_file():
                pred_graph = json.loads(sg_path.read_text(encoding="utf-8"))
                pred = execute_spatial_program(pred_graph, q["program"])
                if q["category"] == "occlusion_presence":
                    pred_cmp = "yes" if pred else "no"
                else:
                    pred_cmp = str(pred)
                ok = str(q["answer"]).lower() == str(pred_cmp).lower()
                print(f"   Predicted graph pred={pred_cmp!r} [{'PASS' if ok else 'FAIL'}]")
                if not ok:
                    pred_errors += 1
        print()

    if sign_errors:
        print(f"STOP: {sign_errors} sign error(s). Do not flip depth convention.")
        return 1
    print(f"Done. GT edges checked={checked} edge_miss={edge_errors} pred_mismatch={pred_errors}/{len(occ_qs)}")
    return 0 if edge_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
