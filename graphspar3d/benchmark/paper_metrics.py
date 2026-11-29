"""Compute paper-table metrics from CLEVR evaluation artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from graphspar3d.benchmark.answer_matcher import answers_match
from graphspar3d.benchmark.dataset_paths import resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions
from graphspar3d.benchmark.node_recall import compute_node_recall

SPATIAL_EDGE_RELS = (
    "left_of",
    "right_of",
    "front_of",
    "behind",
    "occludes",
    "occluded_by",
)


@dataclass
class MetricProvenance:
    metric: str
    source: str
    detail: str = ""


def _read_json(path: Path) -> Optional[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _pred_edges_mapped(
    scene_graph: dict,
    pred_to_gt: Dict[str, str],
) -> Set[Tuple[str, str, str]]:
    edges: Set[Tuple[str, str, str]] = set()
    for edge in scene_graph.get("edges", []):
        rel = edge.get("relation", "")
        if rel not in SPATIAL_EDGE_RELS:
            continue
        src = pred_to_gt.get(edge.get("source", ""))
        tgt = pred_to_gt.get(edge.get("target", ""))
        if src and tgt:
            edges.add((src, tgt, rel))
    return edges


def _gt_edges(scene: dict) -> Set[Tuple[str, str, str]]:
    graph = build_gt_scene_graph(scene, include_occlusion=True)
    return {
        (e["source"], e["target"], e["relation"])
        for e in graph.get("edges", [])
        if e.get("relation") in SPATIAL_EDGE_RELS
    }


def compute_edge_metrics(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
) -> Tuple[dict, List[MetricProvenance]]:
    """Edge precision/recall from predicted vs GT scene graphs."""
    spatial_path = resolve_eval_questions_path(
        cfg, eval_dir=eval_dir, questions_override=questions_path,
    )
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    from graphspar3d.benchmark.node_recall import _match_scene_graph_to_gt, _gt_centroids

    tp = fp = fn = 0
    num_images = 0
    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        qs = by_image[image_fn]
        idx = qs[0].get("image_index")
        if idx is None or idx not in scenes_by_index:
            continue
        scene = scenes_by_index[idx]
        gt_centroids = _gt_centroids(scene["objects"])
        match_tp, _, _, matches = _match_scene_graph_to_gt(folder, sg, gt_centroids)
        if match_tp == 0 and not matches:
            continue
        pred_to_gt = {
            m["pred_id"]: f"obj_{m['gt_index']:02d}"
            for m in matches
        }
        pred_edges = _pred_edges_mapped(sg, pred_to_gt)
        gt_edges = _gt_edges(scene)
        tp += len(pred_edges & gt_edges)
        fp += len(pred_edges - gt_edges)
        fn += len(gt_edges - pred_edges)
        num_images += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    provenance = [
        MetricProvenance(
            "edge_precision",
            "recomputed from scene graphs",
            f"{eval_dir} (05_scene_graph/scene_graph.json vs CLEVR scenes JSON, {num_images} images)",
        ),
        MetricProvenance(
            "edge_recall",
            "recomputed from scene graphs",
            f"relations: {', '.join(SPATIAL_EDGE_RELS)}",
        ),
    ]
    return {
        "edge_precision": round(precision, 4),
        "edge_recall": round(recall, 4),
        "num_images": num_images,
        "edge_true_positives": tp,
        "edge_false_positives": fp,
        "edge_false_negatives": fn,
    }, provenance


def load_node_recall_metrics(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
    recompute: bool = False,
) -> Tuple[dict, List[MetricProvenance], str]:
    """Load or compute node recall aggregate metrics."""
    report_path = eval_dir / "node_recall_report.json"
    source = str(report_path)
    if recompute or not report_path.is_file():
        report = compute_node_recall(
            eval_dir.resolve(), dataset, split, cfg,
            questions_path=questions_path,
        )
        if report.get("num_images", 0) > 0 and not report.get("error"):
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        source = "recomputed via scripts/check_node_recall.compute_node_recall"
    else:
        report = _read_json(report_path) or {}

    if report.get("error") or report.get("num_images", 0) == 0:
        report = compute_node_recall(
            eval_dir.resolve(), dataset, split, cfg,
            questions_path=questions_path,
        )
        source = "recomputed via scripts/check_node_recall.compute_node_recall (report empty/missing)"

    aggregate = report.get("aggregate", {})
    per_image = report.get("per_image", [])
    total_pred = sum(r.get("pred_nodes", 0) for r in per_image)
    total_gt = sum(r.get("gt_objects", 0) for r in per_image)
    total_fn = sum(r.get("false_negatives", 0) for r in per_image)
    avg_pred = total_pred / max(len(per_image), 1)

    metrics = {
        "object_recall": aggregate.get("object_recall"),
        "duplicate_rate": aggregate.get("duplicate_rate"),
        "missing_node_rate": round(total_fn / max(total_gt, 1), 4),
        "nodes_detected_avg": round(avg_pred, 4),
        "total_predicted_nodes": total_pred,
        "total_gt_nodes": total_gt,
        "num_images": report.get("num_images", len(per_image)),
    }
    provenance = [
        MetricProvenance("object_recall", source, "aggregate.object_recall"),
        MetricProvenance("duplicate_rate", source, "aggregate.duplicate_rate"),
        MetricProvenance("missing_node_rate", source, "sum(false_negatives) / sum(gt_objects)"),
        MetricProvenance("nodes_detected", source, "mean(per_image.pred_nodes)"),
    ]
    return metrics, provenance, source


def load_qa_accuracy(
    eval_dir: Path,
    *,
    recompute_from_results: bool = False,
) -> Tuple[Optional[float], MetricProvenance]:
    summary_path = eval_dir / "summary.json"
    if not recompute_from_results and summary_path.is_file():
        summary = _read_json(summary_path) or {}
        acc = summary.get("accuracy")
        if acc is not None:
            return float(acc), MetricProvenance("qa_accuracy", str(summary_path), "accuracy")

    results_path = eval_dir / "clevr_results.json"
    if results_path.is_file():
        rows = _read_json(results_path) or []
        graded = [r for r in rows if r.get("correct") is not None]
        if graded:
            acc = sum(1 for r in graded if r["correct"]) / len(graded)
            return round(acc, 4), MetricProvenance(
                "qa_accuracy", str(results_path), "recomputed from clevr_results.json",
            )

    ceiling_path = eval_dir / "spatial_ceiling.json"
    ceiling = _read_json(ceiling_path)
    if ceiling and ceiling.get("pipeline_reported_accuracy") is not None:
        return float(ceiling["pipeline_reported_accuracy"]), MetricProvenance(
            "qa_accuracy", str(ceiling_path), "pipeline_reported_accuracy (fallback)",
        )

    return None, MetricProvenance("qa_accuracy", "unavailable", "summary.json / clevr_results.json missing")


def load_graph_accuracy(eval_dir: Path) -> Tuple[Optional[float], MetricProvenance]:
    ceiling_path = eval_dir / "spatial_ceiling.json"
    ceiling = _read_json(ceiling_path)
    if ceiling and ceiling.get("predicted_graph_accuracy") is not None:
        return float(ceiling["predicted_graph_accuracy"]), MetricProvenance(
            "graph_accuracy", str(ceiling_path), "predicted_graph_accuracy",
        )
    return None, MetricProvenance(
        "graph_accuracy", "unavailable",
        "spatial_ceiling.json missing — run python -m graphspar3d.benchmark.spatial_ceiling",
    )


def compute_scene_graph_quality(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
    recompute_node_recall: bool = False,
) -> Tuple[dict, List[MetricProvenance]]:
    """Table 2 metrics from evaluation directory."""
    provenance: List[MetricProvenance] = []
    node_metrics, node_prov, _ = load_node_recall_metrics(
        eval_dir, dataset, split, cfg,
        questions_path=questions_path,
        recompute=recompute_node_recall,
    )
    provenance.extend(node_prov)

    edge_metrics, edge_prov = compute_edge_metrics(
        eval_dir, dataset, split, cfg, questions_path=questions_path,
    )
    provenance.extend(edge_prov)

    graph_acc, graph_prov = load_graph_accuracy(eval_dir)
    provenance.append(graph_prov)

    result = {
        "nodes_detected": node_metrics["nodes_detected_avg"],
        "total_predicted_nodes": node_metrics["total_predicted_nodes"],
        "total_gt_nodes": node_metrics["total_gt_nodes"],
        "edge_precision": edge_metrics["edge_precision"],
        "edge_recall": edge_metrics["edge_recall"],
        "graph_accuracy": graph_acc,
        "duplicate_rate": node_metrics["duplicate_rate"],
        "missing_node_rate": node_metrics["missing_node_rate"],
        "num_images": node_metrics["num_images"],
    }
    return result, provenance


def load_ablation_row_metrics(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
    *,
    questions_path: Optional[Path] = None,
) -> Tuple[dict, List[MetricProvenance]]:
    """Metrics for one mask-ablation configuration directory."""
    provenance: List[MetricProvenance] = []
    node_metrics, node_prov, node_source = load_node_recall_metrics(
        eval_dir, dataset, split, cfg, questions_path=questions_path,
    )
    provenance.extend(node_prov)

    qa_acc, qa_prov = load_qa_accuracy(eval_dir)
    provenance.append(qa_prov)

    row = {
        "duplicate_rate": node_metrics.get("duplicate_rate"),
        "object_recall": node_metrics.get("object_recall"),
        "qa_accuracy": qa_acc,
    }
    manifest = _read_json(eval_dir / "ablation_manifest.json")
    if manifest:
        provenance.append(MetricProvenance(
            "configuration", str(eval_dir / "ablation_manifest.json"), manifest.get("configuration", ""),
        ))
    return row, provenance


def format_provenance_lines(provenance: List[MetricProvenance]) -> List[str]:
    lines = []
    seen = set()
    for item in provenance:
        key = (item.metric, item.source)
        if key in seen:
            continue
        seen.add(key)
        line = f"{item.metric}\n-> {item.source}"
        if item.detail:
            line += f" ({item.detail})"
        lines.append(line)
    return lines
