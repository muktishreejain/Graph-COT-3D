"""Qualitative example generation: render GT/predicted scene graph diagrams
for a hand-selected-free (stratified, non-cherry-picked) sample of images and
build an accompanying manifest table with per-image fidelity, GED, and one
representative question/answer pair.

Selection is stratified by fidelity rank (evenly spaced percentiles of the
fidelity distribution) rather than picking whichever images best fit a
narrative -- the dataset-wide correlation between fidelity and GED is weak
(see the caption written into the manifest), so this module reports the
real, noisy relationship rather than fabricating a cleaner one.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

DPI = 300

# Relations excluded from the *diagram* only (not from GED/fidelity, which
# use the full relation set) because "near"/"overlap" are near-complete on
# CLEVR scenes and make the node-link diagram unreadable.
_DIAGRAM_SKIP_RELATIONS = {"near", "overlap"}

_COLOR_MAP = {
    "red": "#C44E52",
    "green": "#55A868",
    "blue": "#4C72B0",
    "yellow": "#DDB744",
    "purple": "#8172B2",
    "cyan": "#64B5CD",
    "brown": "#937860",
    "gray": "#8C8C8C",
    "unknown": "#D9D9D9",
}

_SHAPE_MARKER = {"cube": "s", "sphere": "o", "cylinder": "^", "unknown": "D"}


def select_stratified_examples(fidelity_df: pd.DataFrame, ged_df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Pick ``n`` images evenly spaced across the fidelity distribution.

    Deterministic and non-cherry-picked: sorts all images by fidelity
    (descending) and takes evenly spaced percentile positions, so the
    selection reflects the real (weakly correlated) fidelity/GED
    relationship rather than hand-picked points that fit a narrative.
    """
    merged = fidelity_df.merge(ged_df, on="image_id", how="inner")
    merged = merged.sort_values(["fidelity", "ged"], ascending=[False, True]).reset_index(drop=True)
    idx = np.linspace(0, len(merged) - 1, num=min(n, len(merged))).round().astype(int)
    idx = sorted(set(idx.tolist()))
    return merged.iloc[idx].reset_index(drop=True)


def _diagram_digraph(graph_json: dict) -> nx.DiGraph:
    g = nx.DiGraph()
    for node in graph_json.get("nodes", []):
        nid = str(node.get("id"))
        g.add_node(
            nid,
            color=str(node.get("color", "unknown")).lower(),
            shape=str(node.get("shape", "unknown")).lower(),
            size=str(node.get("size", "")).lower(),
        )
    for edge in graph_json.get("edges", []):
        rel = str(edge.get("relation", ""))
        if rel in _DIAGRAM_SKIP_RELATIONS:
            continue
        src, tgt = str(edge.get("source")), str(edge.get("target"))
        if src not in g or tgt not in g:
            continue
        if g.has_edge(src, tgt):
            g[src][tgt]["label"] = g[src][tgt]["label"] + "/" + rel
        else:
            g.add_edge(src, tgt, label=rel)
    return g


def draw_scene_graph(graph_json: dict, title: str, out_path: Path) -> None:
    """Render one scene graph (GT or predicted) as a node-link diagram.

    Scene graphs here are near-complete relation graphs (density ~1.0, see
    the graph-statistics analysis), so even with "near"/"overlap" edges
    dropped from the drawing, a handful of objects still produces dozens of
    edges. A circular layout (rather than force-directed) keeps node
    positions stable and readable; edge crossings are an honest reflection
    of graph density, not a rendering artifact.
    """
    g = _diagram_digraph(graph_json)
    fig, ax = plt.subplots(figsize=(9, 8))

    if g.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "empty graph", ha="center", va="center")
        ax.axis("off")
        ax.set_title(title, fontsize=12)
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        return

    pos = nx.circular_layout(sorted(g.nodes()))

    by_shape: Dict[str, List[str]] = {}
    for nid, attrs in g.nodes(data=True):
        by_shape.setdefault(attrs.get("shape", "unknown"), []).append(nid)

    for shape, node_ids in by_shape.items():
        colors = [_COLOR_MAP.get(g.nodes[n]["color"], _COLOR_MAP["unknown"]) for n in node_ids]
        nx.draw_networkx_nodes(
            g, pos, nodelist=node_ids, node_color=colors,
            node_shape=_SHAPE_MARKER.get(shape, "D"), node_size=1400,
            edgecolors="black", linewidths=1.2, ax=ax,
        )

    nx.draw_networkx_labels(
        g, pos,
        labels={n: n.replace("obj_", "#") for n in g.nodes()},
        font_size=10, font_weight="bold", ax=ax,
    )
    nx.draw_networkx_edges(
        g, pos, ax=ax, arrows=True, arrowsize=10, width=0.8, alpha=0.55,
        connectionstyle="arc3,rad=0.15", edge_color="#666666",
    )
    edge_labels = {(u, v): d["label"] for u, v, d in g.edges(data=True)}
    nx.draw_networkx_edge_labels(
        g, pos, edge_labels=edge_labels, font_size=5.5, ax=ax,
        bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.75},
        rotate=False,
    )

    ax.set_title(title, fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _example_qa(predictions_json: Optional[dict]) -> Dict[str, str]:
    if not predictions_json or not predictions_json.get("predictions"):
        return {"question": "", "predicted_answer": "", "ground_truth_answer": ""}
    q = predictions_json["predictions"][0]
    return {
        "question": str(q.get("question", "")),
        "predicted_answer": str(q.get("prediction", "")),
        "ground_truth_answer": str(q.get("ground_truth", "")),
    }


def analyze_anchor_divergence(
    pred_graph_json: dict,
    gt_graph_json: dict,
    anchor_color: str,
    anchor_shape: str,
) -> Optional[Dict[str, object]]:
    """Explain a GED/fidelity divergence for one image via its query anchor.

    CLEVR question templates for a given image are almost always phrased
    relative to one anchor object ("how many objects are to the left of the
    X"). GED scores every pairwise relation in the graph uniformly, but an
    image's fidelity only depends on the small slice of edges touching that
    anchor -- so a graph can have many real errors elsewhere (high GED) yet
    perfect fidelity if the anchor's own relations are correct, or few
    total errors (low GED) yet collapsed fidelity if those few errors are
    concentrated exactly on the anchor most questions depend on.

    Returns per-anchor mismatch counts (using the same bipartite node
    correspondence GED itself uses), split into left/right-of mismatches
    (the relation most CLEVR count/compare questions depend on) versus
    other relation types, plus the totals for context. Returns None if the
    anchor object isn't present in the ground-truth graph.
    """
    from .ged_eval import _bipartite_node_matching
    from .graph_convert import scene_graph_json_to_nx

    g1 = scene_graph_json_to_nx(pred_graph_json)
    g2 = scene_graph_json_to_nx(gt_graph_json)
    mapping, _ = _bipartite_node_matching(g1, g2)

    gt_anchor = next(
        (n["id"] for n in gt_graph_json.get("nodes", [])
         if n.get("color") == anchor_color and n.get("shape") == anchor_shape),
        None,
    )
    if gt_anchor is None:
        return None
    pred_anchor = next((pn for pn, gn in mapping.items() if gn == gt_anchor), None)

    total_mismatch = 0
    anchor_mismatch = 0
    anchor_lr_mismatch = 0
    for u1 in mapping:
        for u2 in mapping:
            if u1 == u2:
                continue
            v1, v2 = mapping[u1], mapping[u2]
            r1 = g1[u1][u2]["relations"] if g1.has_edge(u1, u2) else frozenset()
            r2 = g2[v1][v2]["relations"] if g2.has_edge(v1, v2) else frozenset()
            if r1 == r2:
                continue
            total_mismatch += 1
            if pred_anchor is not None and (u1 == pred_anchor or u2 == pred_anchor):
                anchor_mismatch += 1
                lr1 = {x for x in r1 if x in ("left_of", "right_of")}
                lr2 = {x for x in r2 if x in ("left_of", "right_of")}
                if lr1 != lr2:
                    anchor_lr_mismatch += 1

    return {
        "anchor": f"{anchor_color} {anchor_shape}",
        "anchor_matched": pred_anchor is not None,
        "total_mismatched_pairs": total_mismatch,
        "anchor_mismatched_pairs": anchor_mismatch,
        "anchor_left_right_mismatched_pairs": anchor_lr_mismatch,
    }


def build_qualitative_examples(pairs, out_dir: Path, n: int = 25) -> tuple[pd.DataFrame, float]:
    """Select ``n`` stratified images, render GT/predicted diagrams for each.

    Returns (manifest DataFrame, dataset-wide fidelity/GED Pearson
    correlation computed over *all* pairs passed in -- not just the
    selected subset -- so the manifest can be captioned honestly.
    """
    from .aggregate import fidelity_dataframe, ged_dataframe
    from .executability_eval import compute_fidelity
    from .consistency_eval import compute_consistency
    from .ged_eval import compute_ged_for_pairs
    from .io_utils import load_json

    graphs_dir = out_dir / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    pred_graphs = {p.image_id: load_json(p.pred_path) for p in pairs}
    gt_graphs = {p.image_id: load_json(p.gt_path) for p in pairs}

    ged_results = compute_ged_for_pairs(pairs, workers=1)
    ged_df = ged_dataframe(ged_results)

    consistency_by_image = {
        p.image_id: compute_consistency(p.image_id, pred_graphs[p.image_id]).consistency_score
        for p in pairs
    }
    fidelity_results = []
    predictions_by_image: Dict[str, Optional[dict]] = {}
    for p in pairs:
        preds_json = load_json(p.predictions_path) if p.predictions_path else None
        predictions_by_image[p.image_id] = preds_json
        fidelity_results.append(
            compute_fidelity(
                p.image_id, pred_graphs[p.image_id], gt_graphs[p.image_id],
                consistency_by_image[p.image_id], preds_json,
            )
        )
    fidelity_df = fidelity_dataframe(fidelity_results)
    full_merged = fidelity_df.merge(ged_df, on="image_id", how="inner")
    full_correlation = float(full_merged["fidelity"].corr(full_merged["ged"]))

    selected = select_stratified_examples(fidelity_df, ged_df, n=n)

    rows = []
    for _, r in selected.iterrows():
        image_id = r["image_id"]
        # Sanitize for use in filenames (source directory names can contain
        # spaces, e.g. a manually-renamed "image_000101 F"); LaTeX
        # \includegraphics and some Markdown renderers choke on those, so
        # the on-disk file uses a safe name while the table keeps the real
        # directory name for traceability back to outputs/.
        safe_id = image_id.replace(" ", "_")
        gt_png = graphs_dir / f"{safe_id}_gt.png"
        pred_png = graphs_dir / f"{safe_id}_pred.png"
        draw_scene_graph(gt_graphs[image_id], f"{image_id} -- Ground Truth", gt_png)
        draw_scene_graph(pred_graphs[image_id], f"{image_id} -- Predicted", pred_png)

        qa = _example_qa(predictions_by_image.get(image_id))
        rows.append(
            {
                "Image": image_id,
                "GT Graph": f"graphs/{gt_png.name}",
                "Predicted Graph": f"graphs/{pred_png.name}",
                "Fidelity (%)": round(100.0 * r["fidelity"], 1),
                "GED": r["ged"],
                "Num Questions": int(r["num_questions"]),
                "Num Correct": int(r["num_correct"]),
                "Example Question": qa["question"],
                "Predicted Answer": qa["predicted_answer"],
                "Ground Truth Answer": qa["ground_truth_answer"],
            }
        )

    return pd.DataFrame(rows), full_correlation


def write_manifest(df: pd.DataFrame, out_dir: Path, correlation: float) -> None:
    """Write the manifest as CSV, LaTeX, and a Markdown gallery with inline thumbnails."""
    from .tables import save_table

    save_table(
        df, "qualitative_examples", out_dir,
        caption=(
            f"Qualitative examples spanning the observed fidelity range "
            f"(dataset-wide Pearson correlation between fidelity and GED: r={correlation:.3f})."
        ),
        label="tab:qualitative_examples",
    )

    lines = [
        "# Qualitative Scene Graph Examples\n",
        f"25 images sampled at even percentile intervals of the fidelity distribution "
        f"(not cherry-picked). Dataset-wide correlation between fidelity and GED across "
        f"all 500 images: **r = {correlation:.3f}** (weak) -- these examples illustrate "
        f"individual cases, not a strong universal trend.\n",
        "| Image | GT Graph | Predicted Graph | Fidelity | GED | Predicted Answer | Ground Truth |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['Image']} | ![gt]({r['GT Graph']}) | ![pred]({r['Predicted Graph']}) "
            f"| {r['Fidelity (%)']:.1f}% | {r['GED']:.0f} | {r['Predicted Answer']} | {r['Ground Truth Answer']} |"
        )
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
