"""Scene-graph consistency validation (antisymmetry, transitivity, front/behind)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple


_INVERSE = {
    "left_of": "right_of",
    "right_of": "left_of",
    "front_of": "behind",
    "behind": "front_of",
}
_TRANSITIVE = ("left_of", "front_of")


def validate_graph_consistency(graph: dict) -> dict:
    """Check antisymmetry, transitivity, and front/behind consistency."""
    edges = graph.get("edges", [])
    nodes = {n["id"]: n for n in graph.get("nodes", [])}

    antisymmetry_violations: List[dict] = []
    transitivity_violations: List[dict] = []
    front_behind_violations: List[dict] = []

    edge_map: Dict[Tuple[str, str, str], dict] = {}
    for e in edges:
        key = (e["source"], e["target"], e.get("relation", ""))
        edge_map[key] = e

    for (src, tgt, rel), e in edge_map.items():
        inv = _INVERSE.get(rel)
        if inv and (tgt, src, inv) in edge_map:
            continue
        if inv and (tgt, src, rel) in edge_map:
            antisymmetry_violations.append({
                "source": src, "target": tgt, "relation": rel,
                "conflict": edge_map[(tgt, src, rel)],
            })

    for rel in _TRANSITIVE:
        adj: Dict[str, Set[str]] = defaultdict(set)
        for (src, tgt, r) in edge_map:
            if r == rel:
                adj[src].add(tgt)
        for a in adj:
            for b in adj[a]:
                for c in adj.get(b, set()):
                    if c not in adj[a]:
                        transitivity_violations.append({
                            "chain": [a, b, c],
                            "relation": rel,
                            "missing": (a, c, rel),
                        })

    for e in edges:
        rel = e.get("relation", "")
        if rel not in ("front_of", "behind"):
            continue
        src, tgt = e["source"], e["target"]
        ns, nt = nodes.get(src), nodes.get(tgt)
        if not ns or not nt:
            continue
        sz, tz = float(ns.get("z", ns.get("centroid", [0, 0, 0])[2])), float(nt.get("z", nt.get("centroid", [0, 0, 0])[2]))
        if rel == "front_of" and sz >= tz:
            front_behind_violations.append({"edge": e, "reason": "front_of but z_src >= z_tgt"})
        if rel == "behind" and sz <= tz:
            front_behind_violations.append({"edge": e, "reason": "behind but z_src <= z_tgt"})

    return {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "antisymmetry_violations": antisymmetry_violations,
        "transitivity_violations": transitivity_violations,
        "front_behind_violations": front_behind_violations,
        "consistent": not (antisymmetry_violations or transitivity_violations or front_behind_violations),
    }
