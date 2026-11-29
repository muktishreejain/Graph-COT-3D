#!/usr/bin/env python3
"""Perception gate: node count + anchor directional counts from scene JSON."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir, resolve_gate_scene_index
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.symgrap.spatial_program import execute_spatial_program

ANCHOR_PROGRAMS = {
    ("yellow", "cube"): {
        "right_of": [
            {"function": "scene"}, {"function": "filter_yellow_cube"},
            {"function": "unique"}, {"function": "relate_right_of"}, {"function": "count"},
        ],
        "left_of": [
            {"function": "scene"}, {"function": "filter_yellow_cube"},
            {"function": "unique"}, {"function": "relate_left_of"}, {"function": "count"},
        ],
        "front_of": [
            {"function": "scene"}, {"function": "filter_yellow_cube"},
            {"function": "unique"}, {"function": "relate_front_of"}, {"function": "count"},
        ],
        "behind": [
            {"function": "scene"}, {"function": "filter_yellow_cube"},
            {"function": "unique"}, {"function": "relate_behind"}, {"function": "count"},
        ],
    },
    ("cyan", "cylinder"): {
        "right_of": [
            {"function": "scene"}, {"function": "filter_cyan_cylinder"},
            {"function": "unique"}, {"function": "relate_right_of"}, {"function": "count"},
        ],
        "left_of": [
            {"function": "scene"}, {"function": "filter_cyan_cylinder"},
            {"function": "unique"}, {"function": "relate_left_of"}, {"function": "count"},
        ],
        "front_of": [
            {"function": "scene"}, {"function": "filter_cyan_cylinder"},
            {"function": "unique"}, {"function": "relate_front_of"}, {"function": "count"},
        ],
        "behind": [
            {"function": "scene"}, {"function": "filter_cyan_cylinder"},
            {"function": "unique"}, {"function": "relate_behind"}, {"function": "count"},
        ],
    },
}


def _find_anchor(scene: dict, color: str, shape: str) -> int:
    for i, o in enumerate(scene["objects"]):
        if o["color"] == color and o["shape"] == shape:
            return i
    raise KeyError(f"anchor {color} {shape} not in scene")


def _expected_counts(scene: dict, anchor_idx: int) -> Dict[str, int]:
    rels = scene["relationships"]
    return {
        "right_of": len(rels["right"][anchor_idx]),
        "left_of": len(rels["left"][anchor_idx]),
        "front_of": len(rels["front"][anchor_idx]),
        "behind": len(rels["behind"][anchor_idx]),
    }


def _gate_anchors(scene: dict) -> List[Tuple[str, str]]:
    present = {(o["color"], o["shape"]) for o in scene["objects"]}
    return [k for k in ANCHOR_PROGRAMS if k in present]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--image-index", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--legacy-full-path",
        action="store_true",
        help="Run phases 06-09 + visualizations (slow; for before/after comparison only).",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Write runtime/memory debug artifacts to outputs/debug/.",
    )
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    gate_cfg = cfg.get("eval", {}).get("gate", {})
    dataset = args.dataset or gate_cfg.get("dataset", "clevr")
    split = args.split or gate_cfg.get("split", "val")
    scene_index = args.image_index if args.image_index is not None else resolve_gate_scene_index(cfg)
    image_fn = f"CLEVR_{split}_{scene_index:06d}.png"

    images_dir, _, scenes_path = resolve_paths(dataset, split, cfg)
    image_path = images_dir / image_fn
    if not image_path.exists():
        print(f"FAIL: image not found: {image_path}")
        return 1

    skip_viz = not args.legacy_full_path
    phase_label = "Phases 1-9" if args.legacy_full_path else "Phases 1-5 (perception only)"
    print(f"Running pipeline {phase_label} on {image_fn} ...")

    from graphspar3d.benchmark.image_runner import (
        copy_gate_artifacts,
        copy_phase_artifacts,
        enrich_graph,
        run_extended_phases,
        run_perception_pipeline,
        save_image_artifacts,
    )
    from graphspar3d.utils.runtime_profile import RuntimeProfiler

    debug_dir = PROJECT_ROOT / "outputs" / "debug"
    profiler = RuntimeProfiler(label="gate_perception") if args.profile else None
    if profiler is not None:
        profiler.mark_process_info()

    t0 = time.perf_counter()
    if profiler is not None:
        profiler.start("gate_total")

    pipe = run_perception_pipeline(
        image_path,
        PROJECT_ROOT,
        device=args.device,
        clevr_config=cfg,
        skip_visualizations=skip_viz,
        runtime_profiler=profiler,
    )
    graph = enrich_graph(pipe["scene_graph"], probabilistic=False)
    run_dir = Path(pipe["run_dir"])

    if args.legacy_full_path:
        try:
            if profiler is not None:
                profiler.start("phases_06_09")
            run_extended_phases(
                run_dir, Path(pipe["scene_graph_path"]),
                "How many objects are to the right of the yellow cube?",
                project_root=PROJECT_ROOT,
            )
            if profiler is not None:
                profiler.end("phases_06_09")
        except Exception as exc:
            if profiler is not None:
                profiler.end("phases_06_09", status="failed")
            print(f"WARN: phases 06-09: {exc}")

    gate_out = resolve_eval_output_dir(cfg, dataset, split, "gate") / image_folder_name(image_fn)
    gate_out.mkdir(parents=True, exist_ok=True)
    if args.legacy_full_path:
        copy_phase_artifacts(run_dir, gate_out)
    else:
        copy_gate_artifacts(run_dir, gate_out)
    save_image_artifacts(gate_out, image_path, graph, [], copy_image=True)

    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    gt_scene = scenes[scene_index]
    gt_n = len(gt_scene["objects"])
    pred_n = len(graph.get("nodes", []))

    print(f"\n=== Node count ===")
    node_ok = pred_n == gt_n
    print(f"  pred={pred_n} gt={gt_n} [{'PASS' if node_ok else 'FAIL'}]")

    all_ok = node_ok
    for color, shape in _gate_anchors(gt_scene):
        anchor_idx = _find_anchor(gt_scene, color, shape)
        expected = _expected_counts(gt_scene, anchor_idx)
        programs = ANCHOR_PROGRAMS[(color, shape)]
        print(f"\n=== {color} {shape} (anchor idx {anchor_idx}) ===")
        for rel, exp in expected.items():
            pred = execute_spatial_program(graph, programs[rel])
            ok = int(pred) == exp
            print(f"  {rel}: pred={pred} expected={exp} [{'PASS' if ok else 'FAIL'}]")
            if not ok:
                all_ok = False

    elapsed = round(time.perf_counter() - t0, 1)
    if profiler is not None:
        profiler.end("gate_total", gate_passed=all_ok, elapsed_s=elapsed)
        profiler.write(debug_dir)

    print(f"\nGraph: {pred_n} nodes, {len(graph.get('edges', []))} edges")
    print(f"Runtime: {elapsed}s")
    print(f"Artifacts: {gate_out}")
    if args.profile:
        print(f"Debug profile: {debug_dir}")

    if all_ok:
        print("\nGATE PASSED — proceed to full val re-run.")
        return 0
    print("\nGATE FAILED — fix perception before full eval.")
    print("(Exit code 1 = gate criteria not met; the pipeline completed without crashing.)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
