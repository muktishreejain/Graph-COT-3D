"""Plot QA accuracy vs. scene-graph retention (paper Fig. 4) from sparsification ablation outputs.

Reads the ``graph_fidelity_ablation.json`` files written by
``tools/ablation/run_graph_fidelity_ablation.py`` for the CLEVR and CLEVR-CoGenT splits and draws a
grouped bar chart of overall QA accuracy (%) per retention level, with the value printed on each bar.

Example::

    python tools/paper/plot_graph_sparsification.py \
        --clevr  outputs/paper/sparsification_clevr/graph_fidelity_ablation.json \
        --cogent outputs/paper/sparsification_cogent/graph_fidelity_ablation.json \
        --out    outputs/paper/fig4_graph_sparsification.pdf

The original plotting script for the camera-ready figure is not part of this repository. This
script re-draws the same data: the bar values are identical to the published figure, but the
styling may differ.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load_accuracy_by_retention(path: Path) -> dict[int, float]:
    """Return {retention_percent: qa_accuracy_percent} from an ablation JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {round(v["retention"] * 100): 100.0 * v["qa_accuracy"] for v in data["variants"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clevr", type=Path, required=True)
    ap.add_argument("--cogent", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output figure (.pdf/.png/.eps)")
    args = ap.parse_args()

    series = {"CLEVR": load_accuracy_by_retention(args.clevr),
              "CLEVR-CoGenT": load_accuracy_by_retention(args.cogent)}
    levels = sorted(set().union(*[s.keys() for s in series.values()]))
    x = np.arange(len(levels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    for k, (name, acc) in enumerate(series.items()):
        vals = [acc.get(level, np.nan) for level in levels]
        bars = ax.bar(x + (k - 0.5) * width, vals, width, label=name)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom",
                        fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [str(level) for level in levels])
    ax.set_xlabel("Graph Retention (%)")
    ax.set_ylabel("Overall QA Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    for name, acc in series.items():
        print(name, {level: round(v, 2) for level, v in sorted(acc.items())})
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
