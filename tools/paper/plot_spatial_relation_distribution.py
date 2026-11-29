#!/usr/bin/env python3
"""Plot GT vs predicted spatial-relation edge distributions for paper figures."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config, resolve_paths
from graphspar3d.benchmark.eval_paths import resolve_eval_questions_path
from graphspar3d.benchmark.gt_scene_graph import build_gt_scene_graph
from graphspar3d.benchmark.paper_metrics import SPATIAL_EDGE_RELS, _gt_edges, _pred_edges_mapped
from graphspar3d.benchmark.question_loader import image_folder_name
from graphspar3d.benchmark.spatial_questions import load_filtered_spatial_questions

# User-facing relation buckets (occlusion = occludes half of directed pair).
RELATION_ORDER = ("left_of", "right_of", "front_of", "behind", "occluded")
RELATION_LABELS = {
    "left_of": "left_of",
    "right_of": "right_of",
    "front_of": "front_of",
    "behind": "behind",
    "occluded": "occluded",
}
OCCLUSION_RELS = frozenset({"occludes", "occluded_by"})


def _bucket_relation(rel: str) -> str | None:
    if rel in ("left_of", "right_of", "front_of", "behind"):
        return rel
    if rel in OCCLUSION_RELS:
        return "occluded"
    return None


def _count_relations(edges: Iterable[Tuple[str, str, str]]) -> Counter:
    counts: Counter = Counter()
    for _src, _tgt, rel in edges:
        bucket = _bucket_relation(rel)
        if bucket:
            counts[bucket] += 1
    return counts


def _normalize_counts(counts: Counter, order: Tuple[str, ...]) -> List[float]:
    total = sum(counts.get(r, 0) for r in order)
    if total <= 0:
        return [0.0] * len(order)
    return [100.0 * counts.get(r, 0) / total for r in order]


def aggregate_relation_counts(
    eval_dir: Path,
    dataset: str,
    split: str,
    cfg: dict,
) -> dict:
    spatial_path = resolve_eval_questions_path(cfg, eval_dir=eval_dir)
    _, by_image, _ = load_filtered_spatial_questions(spatial_path, dataset, split)
    _, _, scenes_path = resolve_paths(dataset, split, cfg)
    scenes_by_index = {
        s["image_index"]: s
        for s in json.loads(scenes_path.read_text(encoding="utf-8"))["scenes"]
    }

    from graphspar3d.benchmark.node_recall import _gt_centroids, _match_scene_graph_to_gt

    gt_total: Counter = Counter()
    pred_total: Counter = Counter()
    num_images = 0

    for image_fn in sorted(by_image.keys()):
        folder = eval_dir / image_folder_name(image_fn)
        sg_path = folder / "05_scene_graph" / "scene_graph.json"
        if not sg_path.is_file():
            sg_path = folder / "scene_graph.json"
        if not sg_path.is_file():
            continue

        qs = by_image[image_fn]
        idx = qs[0].get("image_index")
        if idx is None or idx not in scenes_by_index:
            continue

        scene = scenes_by_index[idx]
        sg = json.loads(sg_path.read_text(encoding="utf-8"))
        gt_centroids = _gt_centroids(scene["objects"])
        match_tp, _, _, matches = _match_scene_graph_to_gt(folder, sg, gt_centroids)
        if match_tp == 0 and not matches:
            continue

        pred_to_gt = {m["pred_id"]: f"obj_{m['gt_index']:02d}" for m in matches}
        gt_edges = _gt_edges(scene)
        pred_edges = _pred_edges_mapped(sg, pred_to_gt)

        gt_total.update(_count_relations(gt_edges))
        pred_total.update(_count_relations(pred_edges))
        num_images += 1

    gt_raw = {r: int(gt_total.get(r, 0)) for r in RELATION_ORDER}
    pred_raw = {r: int(pred_total.get(r, 0)) for r in RELATION_ORDER}
    gt_pct = dict(zip(RELATION_ORDER, _normalize_counts(gt_total, RELATION_ORDER)))
    pred_pct = dict(zip(RELATION_ORDER, _normalize_counts(pred_total, RELATION_ORDER)))

    return {
        "eval_dir": str(eval_dir),
        "dataset": dataset,
        "split": split,
        "num_images": num_images,
        "gt_counts": gt_raw,
        "pred_counts": pred_raw,
        "gt_percent": gt_pct,
        "pred_percent": pred_pct,
        "gt_total_edges": sum(gt_raw.values()),
        "pred_total_edges": sum(pred_raw.values()),
    }


def plot_distribution(stats: dict, out_base: Path) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })

    labels = [RELATION_LABELS[r] for r in RELATION_ORDER]
    gt_vals = [stats["gt_percent"][r] for r in RELATION_ORDER]
    pred_vals = [stats["pred_percent"][r] for r in RELATION_ORDER]

    y = np.arange(len(labels))
    bar_h = 0.32

    fig, ax = plt.subplots(figsize=(8, 5))
    gt_bars = ax.barh(y + bar_h / 2, gt_vals, height=bar_h, color="#4C72B0", label="GT", edgecolor="white")
    pred_bars = ax.barh(y - bar_h / 2, pred_vals, height=bar_h, color="#C44E52", alpha=0.85,
                        label="Predicted", edgecolor="white", hatch="///")

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Share of spatial / occlusion edges (%)")
    ax.set_title("Spatial Relation Distribution — GT vs Predicted")
    ax.set_xlim(0, max(max(gt_vals), max(pred_vals), 1) * 1.15)
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    for bar, val, raw_key in zip(gt_bars, gt_vals, RELATION_ORDER):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}% ({stats['gt_counts'][raw_key]:,})",
                va="center", ha="left", fontsize=8, color="#2f4f7a")
    for bar, val, raw_key in zip(pred_bars, pred_vals, RELATION_ORDER):
        ax.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}% ({stats['pred_counts'][raw_key]:,})",
                va="center", ha="left", fontsize=8, color="#8b3a3a")

    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for ext in ("pdf", "svg", "png"):
        out = out_base.with_suffix(f".{ext}")
        fig.savefig(out)
        written.append(out)
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/clevr_spatialocc_10k/node_harm_fix_n500",
    )
    parser.add_argument("--dataset", default="clevr")
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "paper/figures/spatial_relation_distribution",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml",
    )
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    stats = aggregate_relation_counts(args.eval_dir, args.dataset, args.split, cfg)
    paths = plot_distribution(stats, args.out)

    json_path = args.out.with_suffix(".json")
    json_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print("\nWrote:")
    for p in paths + [json_path]:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
