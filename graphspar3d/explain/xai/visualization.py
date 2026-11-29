"""Publication-quality XAI visualizations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Set

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

logger = logging.getLogger(__name__)

_CLEVR_COLORS = {
    "red": "#FF4444", "green": "#44BB44", "blue": "#4466FF", "yellow": "#EEEE22",
    "purple": "#BB44FF", "cyan": "#22EEFF", "brown": "#AA6622", "gray": "#AAAAAA",
    "unknown": "#DDDDDD",
}


def render_evidence_graph(
    scene_graph: dict,
    evidence: dict,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Render evidence subgraph as standalone figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    evidence_ids: Set[str] = set(evidence.get("node_ids", []))
    edge_triples = evidence.get("edge_triples", [])

    G = nx.DiGraph()
    node_index = {n["id"]: n for n in scene_graph.get("nodes", [])}
    for nid in evidence_ids:
        if nid in node_index:
            G.add_node(nid, **node_index[nid])
    for triple in edge_triples:
        if len(triple) >= 3:
            G.add_edge(triple[0], triple[1], relation=triple[2])

    fig, ax = plt.subplots(figsize=(10, 8), dpi=dpi)
    if G.number_of_nodes() == 0:
        ax.text(0.5, 0.5, "No evidence nodes", ha="center", va="center")
    else:
        pos = nx.spring_layout(G, seed=42)
        colors = [_CLEVR_COLORS.get(G.nodes[n].get("color", "unknown"), "#DDDDDD") for n in G.nodes]
        nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=1200, ax=ax, edgecolors="black")
        labels = {n: G.nodes[n].get("label", n) for n in G.nodes}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=7, ax=ax)
        nx.draw_networkx_edges(G, pos, ax=ax, arrows=True, edge_color="#555555")
        edge_labels = {(u, v): d.get("relation", "") for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6, ax=ax)

    ax.set_title("Evidence Subgraph", fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Evidence graph → %s", output_path.name)
    return output_path


def render_highlighted_scene_graph(
    scene_graph: dict,
    evidence: dict,
    output_path: Path,
    dpi: int = 200,
) -> Path:
    """Render full scene graph with evidence nodes/edges highlighted."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    evidence_ids: Set[str] = set(evidence.get("node_ids", []))
    evidence_edges = {tuple(t[:3]) for t in evidence.get("edge_triples", []) if len(t) >= 3}

    G = nx.MultiDiGraph()
    for n in scene_graph.get("nodes", []):
        G.add_node(n["id"], **n)
    for e in scene_graph.get("edges", []):
        G.add_edge(e["source"], e["target"], relation=e["relation"])

    fig, ax = plt.subplots(figsize=(12, 9), dpi=dpi)
    pos = nx.spring_layout(G, seed=42) if G.number_of_nodes() else {}

    if G.number_of_nodes() > 0:
        node_colors = [
            "#FF6666" if n in evidence_ids else "#CCCCCC"
            for n in G.nodes
        ]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=900, ax=ax, edgecolors="black")
        labels = {n: G.nodes[n].get("label", n)[:20] for n in G.nodes}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=6, ax=ax)

        ev_edges = [(u, v) for u, v, d in G.edges(data=True)
                    if (u, v, d.get("relation", "")) in evidence_edges]
        other_edges = [(u, v) for u, v in G.edges() if (u, v) not in ev_edges]
        nx.draw_networkx_edges(G, pos, edgelist=other_edges, ax=ax, alpha=0.2, edge_color="#AAAAAA")
        nx.draw_networkx_edges(G, pos, edgelist=ev_edges, ax=ax, edge_color="#CC0000", width=2.5, arrows=True)

    ax.set_title("Scene Graph with Evidence Highlighted", fontsize=12, fontweight="bold")
    ax.axis("off")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Highlighted scene graph → %s", output_path.name)
    return output_path
