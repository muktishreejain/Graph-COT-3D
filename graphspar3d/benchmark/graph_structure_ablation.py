"""Edge-type graph ablations for QA vs graph-quality correlation figures."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.paper_metrics import SPATIAL_EDGE_RELS, _gt_edges, _pred_edges_mapped
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.symgrap.spatial_program import execute_spatial_program

SPATIAL_RELS = frozenset({"left_of", "right_of", "front_of", "behind"})
OCCLUSION_RELS = frozenset({"occludes", "occluded_by"})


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


def apply_graph_variant(graph: dict, variant: str) -> dict:
    """Return a copy of *graph* under the requested structural ablation."""
    g = copy.deepcopy(graph)
    if variant in ("gt_graph", "predicted_full"):
        return g
    if variant == "object_nodes_only":
        g["edges"] = []
        return g
    kept: Set[str]
    if variant == "remove_spatial_edges":
        kept = OCCLUSION_RELS
    elif variant == "remove_occlusion_edges":
        kept = SPATIAL_RELS
    else:
        raise ValueError(f"Unknown variant: {variant}")
    g["edges"] = [e for e in g.get("edges", []) if e.get("relation") in kept]
    return g


def _edge_f1(pred_edges: Set[Tuple[str, str, str]], gt_edges: Set[Tuple[str, str, str]]) -> Tuple[float, float, float]:
    tp = len(pred_edges & gt_edges)
    fp = len(pred_edges - gt_edges)
    fn = len(gt_edges - pred_edges)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return round(precision, 4), round(recall, 4), round(f1, 4)


def _load_pred_graph(folder: Path) -> Optional[dict]:
    for rel in ("05_scene_graph/scene_graph.json", "scene_graph.json"):
        path = folder / rel
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def build_variant_specs() -> List[Dict[str, str]]:
    return [
        {"slug": "object_nodes_only", "label": "Object Nodes Only"},
        {"slug": "remove_spatial_edges", "label": "Remove Spatial Edges"},
        {"slug": "remove_occlusion_edges", "label": "Remove Occlusion Edges"},
        {"slug": "predicted_full", "label": "Predicted Graph"},
        {"slug": "gt_graph", "label": "GT Graph"},
    ]


def compute_qa_vs_graph_quality(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
) -> dict:
    """
    For each graph variant, compute:
      - graph_accuracy: edge F1 vs GT scene graph (matched nodes)
      - qa_accuracy: gold-program accuracy vs question answers
    """
    spatial_path = resolve_eval_questions_path(cfg, eval_dir=eval_dir, questions_override=questions_path)
    questions, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    from graphspar3d.benchmark.node_recall import _gt_centroids, _match_scene_graph_to_gt

    variant_specs = build_variant_specs()
    accum = {
        v["slug"]: {"qa_ok": 0, "qa_total": 0, "tp": 0, "fp": 0, "fn": 0, "num_images": 0}
        for v in variant_specs
    }

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        qs = by_image[image_fn]
        idx = qs[0].get("image_index")
        if idx is None or idx not in scenes_by_index:
            continue
        scene = scenes_by_index[idx]
        gt_graph = build_gt_scene_graph(scene, include_occlusion=True)
        gt_edge_set = _gt_edges(scene)

        pred_graph = _load_pred_graph(folder)
        if pred_graph is None:
            continue

        gt_centroids = _gt_centroids(scene["objects"])
        _, _, _, matches = _match_scene_graph_to_gt(folder, pred_graph, gt_centroids)
        pred_to_gt = {m["pred_id"]: f"obj_{m['gt_index']:02d}" for m in matches}

        for spec in variant_specs:
            slug = spec["slug"]
            if slug == "gt_graph":
                variant_graph = gt_graph
                pred_edges = gt_edge_set
            else:
                variant_graph = apply_graph_variant(pred_graph, slug)
                pred_edges = _pred_edges_mapped(variant_graph, pred_to_gt)

            tp = len(pred_edges & gt_edge_set)
            fp = len(pred_edges - gt_edge_set)
            fn = len(gt_edge_set - pred_edges)
            accum[slug]["tp"] += tp
            accum[slug]["fp"] += fp
            accum[slug]["fn"] += fn
            accum[slug]["num_images"] += 1

            for q in qs:
                if not q.get("program"):
                    continue
                accum[slug]["qa_total"] += 1
                pred_ans = _run_program(variant_graph, q["program"])
                if answers_match(pred_ans, str(q["answer"])):
                    accum[slug]["qa_ok"] += 1

    points = []
    for spec in variant_specs:
        slug = spec["slug"]
        a = accum[slug]
        precision = a["tp"] / max(a["tp"] + a["fp"], 1)
        recall = a["tp"] / max(a["tp"] + a["fn"], 1)
        graph_f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        qa_acc = a["qa_ok"] / max(a["qa_total"], 1)
        points.append({
            "slug": slug,
            "label": spec["label"],
            "graph_accuracy": round(graph_f1, 4),
            "graph_edge_precision": round(precision, 4),
            "graph_edge_recall": round(recall, 4),
            "qa_accuracy": round(qa_acc, 4),
            "qa_correct": a["qa_ok"],
            "qa_total": a["qa_total"],
            "num_images": a["num_images"],
        })

    return {
        "eval_dir": str(eval_dir),
        "dataset": dataset,
        "split": split,
        "num_questions": len([q for q in questions if q.get("program")]),
        "graph_accuracy_metric": "edge_f1_vs_gt (matched nodes, spatial+occlusion relations)",
        "qa_accuracy_metric": "gold CLEVR program execution vs benchmark answers",
        "points": points,
    }
