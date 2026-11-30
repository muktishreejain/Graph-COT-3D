#!/usr/bin/env python3
"""Qwen gate: run perception + phases 06-09 with Qwen on N sample val images."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_images_dir, resolve_eval_output_dir
from graphspar3d.benchmark.image_runner import copy_phase_artifacts, enrich_graph, run_extended_phases, run_perception_pipeline, save_image_artifacts
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen validation gate on sample images")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_images", type=int, default=2)
    parser.add_argument("--image-indices", type=int, nargs="*", default=None)
    parser.add_argument("--require_llm", action="store_true")
    parser.add_argument("--no_qwen", action="store_true")
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    eval_cfg = cfg.get("eval", {})
    gate_cfg = eval_cfg.get("qwen_gate", {})
    dataset = args.dataset or eval_cfg.get("gate", {}).get("dataset", "clevr")
    split = args.split or eval_cfg.get("gate", {}).get("split", "val")
    use_qwen = not args.no_qwen and bool(eval_cfg.get("use_qwen", True))

    images_dir, _, _ = resolve_paths(dataset, split, cfg)
    override = resolve_eval_images_dir(cfg, dataset, split)
    if override is not None:
        images_dir = override

    indices = args.image_indices or gate_cfg.get("sample_image_indices", [14482, 330])
    indices = list(indices)[: max(args.num_images, 1)]

    spatial_path = resolve_spatial_questions_path(cfg)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split, cfg)

    gate_root = resolve_eval_output_dir(cfg, dataset, split, "qwen_gate")
    results = []
    all_ok = True

    for image_index in indices:
        image_fn = f"CLEVR_{split}_{image_index:06d}.png"
        image_path = images_dir / image_fn
        if not image_path.is_file():
            print(f"FAIL: missing image {image_path}")
            all_ok = False
            continue

        questions = by_image.get(image_fn, [])
        question = questions[0]["question"] if questions else "How many objects are in the scene?"
        print(f"\n=== Qwen gate: {image_fn} ===")
        print(f"Question: {question[:100]}")

        pipe = run_perception_pipeline(
            image_path, PROJECT_ROOT, device=args.device, clevr_config=cfg,
        )
        graph = enrich_graph(pipe["scene_graph"], probabilistic=False)
        run_dir = Path(pipe["run_dir"])
        sg_path = Path(pipe["scene_graph_path"])

        p25 = run_extended_phases(
            run_dir, sg_path, question,
            project_root=PROJECT_ROOT,
            use_qwen=use_qwen,
        )

        out_dir = gate_root / image_folder_name(image_fn)
        out_dir.mkdir(parents=True, exist_ok=True)
        copy_phase_artifacts(run_dir, out_dir)
        save_image_artifacts(out_dir, image_path, graph, [], copy_image=True)

        fa = p25.get("final_answer", {})
        llm_used = bool(fa.get("llm_used"))
        phases_ok = bool(p25.get("success"))
        n_nodes = len(graph.get("nodes", []))
        print(f"  nodes={n_nodes} phases_ok={phases_ok} llm_used={llm_used} answer={fa.get('answer')!r}")

        entry = {
            "image": image_fn,
            "image_index": image_index,
            "question": question,
            "nodes": n_nodes,
            "phases_ok": phases_ok,
            "llm_used": llm_used,
            "answer": fa.get("answer"),
            "output_dir": str(out_dir),
            "phase_execution": p25.get("phase_execution", []),
        }
        results.append(entry)
        if not phases_ok:
            all_ok = False
        if args.require_llm and use_qwen and not llm_used:
            all_ok = False

    report = {
        "dataset": dataset,
        "split": split,
        "use_qwen": use_qwen,
        "samples": results,
        "all_ok": all_ok,
    }
    gate_root.mkdir(parents=True, exist_ok=True)
    (gate_root / "qwen_gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport: {gate_root / 'qwen_gate_report.json'}")

    if all_ok:
        print("QWEN GATE PASSED")
        return 0
    print("QWEN GATE FAILED — inspect phase errors under qwen_gate/")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
