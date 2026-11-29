"""Replay scene-graph degradation ablations without rerunning perception."""

from __future__ import annotations

import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from graphspar3d.benchmark.answer_matcher import normalize_answer
from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.image_runner import answer_questions
from graphspar3d.benchmark.paper_metrics import compute_edge_metrics, load_node_recall_metrics
from graphspar3d.benchmark.question_loader import image_folder_name, load_questions_by_image
from graphspar3d.benchmark.report import aggregate_summary, build_result_records


def degrade_scene_graph(scene_graph: dict, retention: float) -> dict:
    """Remove a deterministic fraction of nodes and their incident edges."""
    if not 0.0 <= retention <= 1.0:
        raise ValueError(f"retention must be in [0, 1], got {retention}")
    if retention >= 1.0:
        return copy.deepcopy(scene_graph)

    graph = copy.deepcopy(scene_graph)
    nodes = graph.get("nodes", [])
    if not nodes:
        return graph

    remove_count = int(len(nodes) * (1.0 - retention))
    if remove_count <= 0:
        return graph
    remove_count = min(remove_count, len(nodes) - 1)

    remove_ids = {node["id"] for node in nodes[:remove_count]}
    kept_nodes = [node for node in nodes if node.get("id") not in remove_ids]
    graph["nodes"] = kept_nodes

    kept_edges = []
    for edge in graph.get("edges", []):
        src = edge.get("source")
        tgt = edge.get("target")
        if src in remove_ids or tgt in remove_ids:
            continue
        kept_edges.append(edge)
    graph["edges"] = kept_edges
    return graph


def build_variant_specs() -> List[Dict[str, Any]]:
    return [
        {"slug": "full", "label": "Full graph", "retention": 1.0, "removed_fraction": 0.0},
        {"slug": "retention_75", "label": "75% retention", "retention": 0.75, "removed_fraction": 0.25},
        {"slug": "retention_50", "label": "50% retention", "retention": 0.50, "removed_fraction": 0.50},
        {"slug": "retention_25", "label": "25% retention", "retention": 0.25, "removed_fraction": 0.75},
        {"slug": "retention_10", "label": "10% retention", "retention": 0.10, "removed_fraction": 0.90},
    ]


def _load_source_graph(eval_dir: Path, image_filename: str) -> Optional[dict]:
    folder = eval_dir / image_folder_name(image_filename)
    for rel in ("05_scene_graph/scene_graph.json", "scene_graph.json"):
        path = folder / rel
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def _write_run_manifest(out_dir: Path, dataset: str, split: str, run_tag: str, questions_path: Path) -> None:
    manifest = {
        "dataset": dataset,
        "split": split,
        "run_tag": run_tag,
        "questions_file": str(questions_path),
        "flags": {
            "dataset": dataset,
            "split": split,
            "run_tag": run_tag,
            "questions": str(questions_path),
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def evaluate_graph_fidelity_ablation(
    eval_dir: Path,
    *,
    dataset: str,
    split: str,
    cfg: dict,
    questions_path: Optional[Path] = None,
    output_base: Optional[Path] = None,
    max_images: Optional[int] = None,
) -> dict:
    eval_dir = eval_dir.resolve()
    output_base = (output_base or eval_dir.parent.parent / "paper" / "graph_fidelity_ablation").resolve()
    output_base.mkdir(parents=True, exist_ok=True)

    questions_path = questions_path or resolve_eval_questions_path(cfg, eval_dir=eval_dir)
    questions_path = questions_path.resolve()
    by_image, _ = load_questions_by_image(questions_path)
    if max_images is not None:
        image_names = sorted(by_image.keys())[:max_images]
        by_image = {name: by_image[name] for name in image_names}

    source_summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8")) if (eval_dir / "summary.json").is_file() else {}
    source_node_metrics, _, _ = load_node_recall_metrics(eval_dir, dataset, split, cfg, questions_path=questions_path)
    source_edge_metrics, _ = compute_edge_metrics(eval_dir, dataset, split, cfg, questions_path=questions_path)

    variants = []
    for spec in build_variant_specs():
        if spec["slug"] == "full":
            variants.append({
                **spec,
                "qa_accuracy": source_summary.get("accuracy"),
                "spatial_accuracy": source_summary.get("spatial_accuracy"),
                "object_recall": source_node_metrics.get("object_recall"),
                "edge_recall": source_edge_metrics.get("edge_recall"),
                "edge_precision": source_edge_metrics.get("edge_precision"),
                "duplicate_rate": source_node_metrics.get("duplicate_rate"),
                "num_images": source_summary.get("num_images"),
                "num_questions": source_summary.get("num_questions"),
                "delta_vs_full": 0.0,
                "relative_drop": 0.0,
            })
            continue

        variant_dir = output_base / spec["slug"]
        if variant_dir.exists():
            shutil.rmtree(variant_dir)
        variant_dir.mkdir(parents=True, exist_ok=True)
        _write_run_manifest(variant_dir, dataset, split, spec["slug"], questions_path)

        rows: List[dict] = []
        for image_filename in sorted(by_image.keys()):
            source_graph = _load_source_graph(eval_dir, image_filename)
            if source_graph is None:
                continue
            degraded_graph = degrade_scene_graph(source_graph, spec["retention"])
            target_folder = variant_dir / image_folder_name(image_filename)
            target_folder.mkdir(parents=True, exist_ok=True)
            (target_folder / "scene_graph.json").write_text(json.dumps(degraded_graph, indent=2), encoding="utf-8")

            questions = by_image[image_filename]
            q_payloads = []
            for q in questions:
                item = dict(q)
                item["ground_truth"] = q.get("answer")
                q_payloads.append(item)
            predictions = answer_questions(degraded_graph, q_payloads, log_questions=False)
            for p, q in zip(predictions, questions):
                p["ground_truth"] = q.get("answer")
            rows.extend(build_result_records(
                target_folder.name,
                str(eval_dir / image_folder_name(image_filename) / image_filename),
                predictions,
                has_ground_truth=True,
            ))

        summary = aggregate_summary(rows)
        node_metrics, _, _ = load_node_recall_metrics(variant_dir, dataset, split, cfg, questions_path=questions_path)
        edge_metrics, _ = compute_edge_metrics(variant_dir, dataset, split, cfg, questions_path=questions_path)
        base_accuracy = source_summary.get("accuracy") or 0.0
        accuracy = summary.get("accuracy")
        variants.append({
            **spec,
            "qa_accuracy": accuracy,
            "spatial_accuracy": summary.get("spatial_accuracy"),
            "object_recall": node_metrics.get("object_recall") if node_metrics else None,
            "edge_recall": edge_metrics.get("edge_recall"),
            "edge_precision": edge_metrics.get("edge_precision"),
            "duplicate_rate": node_metrics.get("duplicate_rate") if node_metrics else None,
            "num_images": summary.get("num_images"),
            "num_questions": summary.get("num_questions"),
            "delta_vs_full": round((accuracy or 0.0) - base_accuracy, 4) if accuracy is not None else None,
            "relative_drop": round((base_accuracy - (accuracy or 0.0)) / max(base_accuracy, 1e-9), 4) if accuracy is not None else None,
        })

    report = {
        "dataset": dataset,
        "split": split,
        "source_eval_dir": str(eval_dir),
        "questions_path": str(questions_path),
        "strategy": "deterministic node removal with connected-edge pruning",
        "variants": variants,
        "baseline_accuracy": source_summary.get("accuracy"),
        "baseline_spatial_accuracy": source_summary.get("spatial_accuracy"),
    }
    return report


def write_markdown_report(report: dict, output_path: Path) -> Path:
    lines = [
        "# Graph Fidelity Ablation",
        "",
        f"- Source eval dir: `{report['source_eval_dir']}`",
        f"- Dataset: `{report['dataset']}`",
        f"- Split: `{report['split']}`",
        f"- Strategy: {report['strategy']}",
        "",
        "## Summary",
        "",
        f"- Baseline QA accuracy: **{report['baseline_accuracy']:.4f}**",
        f"- Baseline spatial accuracy: **{report['baseline_spatial_accuracy']:.4f}**",
        "",
        "| Variant | Retention | Node Recall | Edge Recall | QA Accuracy | Δ vs full |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in report.get("variants", []):
        lines.append(
            f"| {entry['label']} | {entry['retention']:.2f} | {entry.get('object_recall', 'n/a')} | {entry.get('edge_recall', 'n/a')} | {entry.get('qa_accuracy', 'n/a')} | {entry.get('delta_vs_full', 'n/a')} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "This ablation progressively removes scene-graph nodes and their incident edges, then re-runs symbolic reasoning on the degraded graph. The goal is to show that downstream QA accuracy falls as graph fidelity decreases.",
        "",
    ])
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_graph_fidelity_ablation(
    eval_dir: Path,
    *,
    dataset: Optional[str] = None,
    split: Optional[str] = None,
    config: Optional[Path] = None,
    questions_path: Optional[Path] = None,
    output_base: Optional[Path] = None,
    max_images: Optional[int] = None,
) -> dict:
    cfg = load_clevr_config(config)
    if dataset is None or split is None:
        manifest_path = eval_dir / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            dataset = dataset or manifest.get("dataset", "clevr")
            split = split or manifest.get("split", "val")
    dataset = dataset or "clevr"
    split = split or "val"
    report = evaluate_graph_fidelity_ablation(
        eval_dir,
        dataset=dataset,
        split=split,
        cfg=cfg,
        questions_path=questions_path,
        output_base=output_base,
        max_images=max_images,
    )
    output_base = Path(output_base or (eval_dir.parent.parent / "paper" / "graph_fidelity_ablation")).resolve()
    json_path = output_base / "graph_fidelity_ablation.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path = output_base / "graph_fidelity_ablation.md"
    write_markdown_report(report, md_path)
    return report
