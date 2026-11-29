#!/usr/bin/env python3
"""Single-image gate: node count + green-cylinder directional counts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import (
    resolve_config_dir,
    resolve_gate_image_filename,
    resolve_gate_scene_index,
)
from graphspar3d.symgrap.spatial_program import execute_spatial_program

GREEN_CYLINDER_PROGRAMS = {
    "right_of": [
        {"function": "scene"},
        {"function": "filter_green_cylinder"},
        {"function": "unique"},
        {"function": "relate_right_of"},
        {"function": "count"},
    ],
    "left_of": [
        {"function": "scene"},
        {"function": "filter_green_cylinder"},
        {"function": "unique"},
        {"function": "relate_left_of"},
        {"function": "count"},
    ],
    "front_of": [
        {"function": "scene"},
        {"function": "filter_green_cylinder"},
        {"function": "unique"},
        {"function": "relate_front_of"},
        {"function": "count"},
    ],
    "behind": [
        {"function": "scene"},
        {"function": "filter_green_cylinder"},
        {"function": "unique"},
        {"function": "relate_behind"},
        {"function": "count"},
    ],
}


def _gt_graph(scene: dict) -> dict:
    nodes = []
    for i, o in enumerate(scene["objects"]):
        nodes.append({
            "id": f"obj_{i:02d}",
            "label": f"{o['size']} {o['color']} {o['shape']}",
            "color": o["color"],
            "shape": o["shape"],
            "size": o["size"],
            "centroid": o["3d_coords"],
        })
    edges = []
    rels = scene["relationships"]
    for rel, key in (
        ("right_of", "right"),
        ("left_of", "left"),
        ("front_of", "front"),
        ("behind", "behind"),
    ):
        for i, nbrs in enumerate(rels[key]):
            for j in nbrs:
                edges.append({"source": f"obj_{j:02d}", "target": f"obj_{i:02d}", "relation": rel})
    return {"nodes": nodes, "edges": edges}


def _expected_direction_counts(scene: dict) -> dict:
    """GT counts for objects relative to green cylinder (anchor index 0 in scene JSON)."""
    anchor = 0
    for i, o in enumerate(scene["objects"]):
        if o["color"] == "green" and o["shape"] == "cylinder":
            anchor = i
            break
    rels = scene["relationships"]
    return {
        "right_of": len(rels["right"][anchor]),
        "left_of": len(rels["left"][anchor]),
        "front_of": len(rels["front"][anchor]),
        "behind": len(rels["behind"][anchor]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--image", default=None, help="Override image filename")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    gate_cfg = cfg.get("eval", {}).get("gate", {})
    dataset = args.dataset or gate_cfg.get("dataset", "clevr")
    split = args.split or gate_cfg.get("split", "val")
    image_fn = args.image or resolve_gate_image_filename(cfg)
    scene_index = resolve_gate_scene_index(cfg)

    images_dir, _, scenes_path = resolve_paths(dataset, split, cfg)
    image_path = images_dir / image_fn
    if not image_path.exists():
        print(f"FAIL: image not found: {image_path}")
        return 1

    print(f"Running pipeline Phases 1-9 on {image_fn} ...")
    from graphspar3d.benchmark.image_runner import (
        copy_phase_artifacts,
        enrich_graph,
        run_extended_phases,
        run_perception_pipeline,
        save_image_artifacts,
    )

    pipe = run_perception_pipeline(
        image_path, PROJECT_ROOT, device=args.device, clevr_config=cfg,
    )
    graph = enrich_graph(pipe["scene_graph"], probabilistic=False)
    run_dir = Path(pipe["run_dir"])
    try:
        run_extended_phases(run_dir, Path(pipe["scene_graph_path"]), "gate", project_root=PROJECT_ROOT)
    except Exception as exc:
        print(f"WARN: phases 06-09: {exc}")

    from graphspar3d.benchmark.eval_paths import resolve_eval_output_dir
    from graphspar3d.benchmark.question_loader import image_folder_name

    gate_out = resolve_eval_output_dir(cfg, dataset, split, "gate") / image_folder_name(image_fn)
    gate_out.mkdir(parents=True, exist_ok=True)
    copy_phase_artifacts(run_dir, gate_out)
    save_image_artifacts(gate_out, image_path, graph, [], copy_image=True)

    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    gt_scene = scenes[scene_index]
    gt_graph = _gt_graph(gt_scene)
    expected = _expected_direction_counts(gt_scene)
    gt_n = len(gt_scene["objects"])
    pred_n = len(graph.get("nodes", []))

    print(f"\n=== Node count ===")
    node_ok = pred_n == gt_n
    print(f"  pred={pred_n} gt={gt_n} [{'PASS' if node_ok else 'FAIL'}]")

    print("\n=== GT scene graph (sanity) ===")
    for rel, exp in expected.items():
        pred = execute_spatial_program(gt_graph, GREEN_CYLINDER_PROGRAMS[rel])
        print(f"  {rel}: {pred} (expected {exp})")

    print("\n=== Predicted scene graph (gate) ===")
    all_ok = node_ok
    for rel, exp in expected.items():
        pred = execute_spatial_program(graph, GREEN_CYLINDER_PROGRAMS[rel])
        ok = int(pred) == exp
        status = "PASS" if ok else "FAIL"
        print(f"  {rel}: pred={pred} expected={exp} [{status}]")
        if not ok:
            all_ok = False

    n_dir = sum(
        1 for e in graph.get("edges", [])
        if e.get("relation") in ("left_of", "right_of", "front_of", "behind")
    )
    print(f"\nGraph: {pred_n} nodes, {len(graph.get('edges', []))} edges ({n_dir} directional)")
    print(f"Artifacts: {gate_out}")

    if all_ok:
        print("\nGATE PASSED — proceed to full val re-run.")
        return 0
    if not node_ok:
        print("\nGATE FAILED — node count mismatch (perception over/under-detection).")
    else:
        print("\nGATE FAILED — directional count mismatch (check edge convention).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
