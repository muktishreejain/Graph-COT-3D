"""Publication-quality (300 dpi) matplotlib figures for the results section."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DPI = 300

plt.rcParams.update(
    {
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "font.size": 11,
        "font.family": "serif",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _save(fig, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def plot_ged_histogram(df: pd.DataFrame, out_path: Path) -> None:
    """Histogram of GED values across all images, with mean/median markers."""
    vals = df["ged"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = min(30, max(10, int(np.sqrt(len(vals)))))
    ax.hist(vals, bins=bins, color="#4C72B0", edgecolor="white", alpha=0.9)
    ax.axvline(np.mean(vals), color="crimson", linestyle="--", linewidth=1.5, label=f"Mean = {np.mean(vals):.2f}")
    ax.axvline(np.median(vals), color="darkorange", linestyle=":", linewidth=1.5, label=f"Median = {np.median(vals):.2f}")
    ax.set_xlabel("Graph Edit Distance (GED)")
    ax.set_ylabel("Number of Images")
    ax.set_title("Distribution of Graph Edit Distance")
    ax.legend(frameon=False)
    _save(fig, out_path)


def plot_consistency(df: pd.DataFrame, out_path: Path, per_image_max: int = 60) -> None:
    """Bar plot of per-image consistency scores (small N) or a distribution
    histogram (large N, where per-image bars would be unreadable)."""
    scores = df["consistency_score"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    if len(df) <= per_image_max:
        order = df.sort_values("consistency_score")
        colors = ["#C44E52" if s < 1.0 else "#55A868" for s in order["consistency_score"]]
        ax.bar(range(len(order)), order["consistency_score"], color=colors)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order["image_id"], rotation=90, fontsize=6)
        ax.set_ylabel("Consistency Score")
        ax.set_xlabel("Image")
        ax.set_title("Scene Graph Consistency Score per Image")
        ax.set_ylim(0, 1.05)
    else:
        bins = min(30, max(10, int(np.sqrt(len(scores)))))
        ax.hist(scores, bins=bins, color="#55A868", edgecolor="white", alpha=0.9)
        ax.axvline(np.mean(scores), color="crimson", linestyle="--", linewidth=1.5, label=f"Mean = {np.mean(scores):.3f}")
        ax.set_xlabel("Consistency Score")
        ax.set_ylabel("Number of Images")
        ax.set_title("Distribution of Scene Graph Consistency Scores")
        ax.legend(frameon=False)

    _save(fig, out_path)


def plot_executability_pie(reason_df: pd.DataFrame, out_path: Path) -> None:
    """Pie chart: executable vs. each non-executable failure reason."""
    labels = reason_df["Reason"].tolist()
    counts = reason_df["Count"].tolist()
    colors = ["#55A868", "#C44E52", "#DD8452", "#8172B2"]

    fig, ax = plt.subplots(figsize=(6, 6))
    nonzero = [(l, c) for l, c in zip(labels, counts) if c > 0]
    if not nonzero:
        nonzero = list(zip(labels, counts))
    labels_nz, counts_nz = zip(*nonzero)
    colors_nz = colors[: len(labels_nz)]

    ax.pie(
        counts_nz,
        labels=labels_nz,
        autopct="%1.1f%%",
        colors=colors_nz,
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1},
    )
    ax.set_title("Symbolic Graph Executability")
    ax.axis("equal")
    _save(fig, out_path)


def plot_graph_stats_bar(summary_df: pd.DataFrame, out_path: Path) -> None:
    """Grouped bar plot comparing predicted vs. GT graph statistics, one
    panel per metric (metrics have very different scales)."""
    metrics = summary_df["Metric"].unique().tolist()
    n = len(metrics)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, metric in enumerate(metrics):
        ax = axes[i]
        sub = summary_df[summary_df["Metric"] == metric]
        sources = sub["Source"].tolist()
        means = sub["Mean"].tolist()
        stds = sub["Std"].tolist()
        colors = ["#4C72B0" if s == "Predicted" else "#55A868" for s in sources]
        ax.bar(sources, means, yerr=stds, capsize=4, color=colors)
        ax.set_title(metric, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.suptitle("Graph Statistics: Predicted vs. Ground Truth", y=1.02)
    fig.tight_layout()
    _save(fig, out_path)
