#!/usr/bin/env python3
"""Replay post-perception filters on SG-failure images only."""
from __future__ import annotations
import argparse, json, shutil, sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.analysis.failure_analysis import _run_answer
from graphspar3d.benchmark.image_runner import answer_questions, enrich_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.rerun_post_perception_filters import apply_post_perception_filters_to_folder
from graphspar3d.benchmark.analysis.roadmap_analysis import _load_graph
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions, resolve_spatial_questions_path
from graphspar3d.psg3d.graph.node_identity import expected_node_ids, needs_contiguous_renumber

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=PROJECT_ROOT / "outputs/background_filter_eval/n500")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs/background_filter_eval/n500/node_harmonization_replay")
    p.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml")
    args = p.parse_args()
    cfg = load_clevr_config(args.config)
    _, by_image, _ = load_filtered_spatial_questions(resolve_spatial_questions_path(cfg), "clevr", "val")
    failures = json.loads((args.source / "failure_analysis/failure_analysis.json").read_text())["failed_questions"]
    sg = [f for f in failures if f.get("root_cause") == "E_scene_graph_construction"]
    images = sorted({f["image_filename"] for f in sg})
    sg_qids = {f["qid"] for f in sg}
    args.out.mkdir(parents=True, exist_ok=True)
    config_dir = PROJECT_ROOT / "configs"
    contiguous = 0
    fixed = broken = 0
    fixed_qids = []
    for fn in images:
        src = args.source / image_folder_name(fn)
        dst = args.out / image_folder_name(fn)
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        apply_post_perception_filters_to_folder(dst, cfg, config_dir=config_dir)
        g = _load_graph(dst)
        if g and not needs_contiguous_renumber(g):
            contiguous += 1
        for q in by_image.get(fn, []):
            if q.get("qid") not in sg_qids:
                continue
            raw = _load_graph(src)
            new = _load_graph(dst)
            if not raw or not new:
                continue
            gt = str(q["answer"])
            was = answers_match(_run_answer(raw, q["program"]), gt)
            now = answers_match(_run_answer(new, q["program"]), gt)
            if not was and now:
                fixed += 1
                fixed_qids.append(q.get("qid"))
            elif was and not now:
                broken += 1
    report = {
        "images": len(images),
        "contiguous_scene_graphs": contiguous,
        "sg_fixed": fixed,
        "sg_broken": broken,
        "est_benchmark_gain_pp": round(100 * fixed / 9980, 3),
        "fixed_qids": fixed_qids,
    }
    (args.out / "replay_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
