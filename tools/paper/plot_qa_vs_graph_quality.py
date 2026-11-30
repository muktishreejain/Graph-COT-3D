#!/usr/bin/env python3
"""Plot QA Accuracy vs Graph Accuracy scatter for graph-structure ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from graphspar3d.benchmark.dataset_paths import load_clevr_config
from graphspar3d.benchmark.graph_structure_ablation import compute_qa_vs_graph_quality


def plot_scatter(report: dict, out_base: Path) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 12,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })

    points = report["points"]
    # Draw low→high fidelity so legend order matches paper narrative.
    order = [
        "object_nodes_only",
        "remove_spatial_edges",
        "remove_occlusion_edges",
        "predicted_full",
        "gt_graph",
    ]
    by_slug = {p["slug"]: p for p in points}
    ordered = [by_slug[s] for s in order if s in by_slug]

    xs = [100 * p["graph_accuracy"] for p in ordered]
    ys = [100 * p["qa_accuracy"] for p in ordered]
    labels = [p["label"] for p in ordered]

    colors = ["#8c564b", "#e377c2", "#ff7f0e", "#4C72B0", "#2ca02c"]
    markers = ["v", "s", "D", "o", "*"]

    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    # y=x reference — strong correlation expected.
    lo = min(min(xs), min(ys)) - 5
    hi = max(max(xs), max(ys)) + 3
    ax.plot([lo, hi], [lo, hi], color="#999999", linestyle="--", linewidth=1.2, label="y = x", zorder=1)

    for i, (x, y, label, color, marker) in enumerate(zip(xs, ys, labels, colors, markers)):
        size = 220 if marker != "*" else 360
        ax.scatter(x, y, s=size, c=color, marker=marker, edgecolors="black", linewidths=0.8, zorder=3)
        offset = (6, 6) if i < 3 else (6, -12 if i == 3 else 8)
        ax.annotate(
            label,
            (x, y),
            textcoords="offset points",
            xytext=offset,
            fontsize=9,
            ha="left",
            va="bottom" if offset[1] >= 0 else "top",
        )

    ax.set_xlabel("Graph Accuracy (%) — edge F1 vs GT")
    ax.set_ylabel("QA Accuracy (%) — gold-program execution")
    ax.set_title("Answer Accuracy vs Graph Quality")
    ax.set_xlim(lo, min(hi, 102))
    ax.set_ylim(lo, min(hi, 102))
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for ext in ("pdf", "svg", "png"):
        out = out_base.with_suffix(f".{ext}")
        fig.savefig(out)
        written.append(out)
    import matplotlib.pyplot as plt_mod
    plt_mod.close(fig)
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
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/clevr_spatialocc_10k.yaml",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "paper/figures/qa_vs_graph_quality",
    )
    args = parser.parse_args()

    cfg = load_clevr_config(args.config)
    report = compute_qa_vs_graph_quality(args.eval_dir, args.dataset, args.split, cfg)
    paths = plot_scatter(report, args.out)

    json_path = args.out.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print("\nWrote:")
    for p in paths + [json_path]:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
