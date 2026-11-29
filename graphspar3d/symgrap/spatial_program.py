"""Execute spatialquestions.json sequential functional programs on a scene graph."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set

from graphspar3d.core.scene_graph_io import (
    build_node_index,
    filter_nodes,
    query_relation_neighbors,
)
from graphspar3d.musep.models.shape_classifier import CLEVR_SHAPES

SIZES = frozenset({"small", "large"})
COLORS = frozenset({
    "gray", "grey", "red", "blue", "green", "yellow", "brown", "purple", "cyan",
})
MATERIALS = frozenset({"rubber", "metal"})


def is_spatial_program(program: List[dict]) -> bool:
    spatial_ops = {
        "counterfactual_remove",
        "query_visibility_gained",
        "query_visibility_gained_single",
        "count_visibility_gained",
        "exist_visibility_gained",
        "query_most_occluded",
        "count_scene_occluded",
        "query_label",
        "query_label_single",
        "count",
        "exist",
        "unique",
        "scene",
    }
    # Official CLEVR programs pass arguments in `value_inputs` (e.g. filter_color + ["red"]) and are
    # executed by the generic CLEVR interpreter. Benchmark (CLEVR-SpatialOcc-10K) programs encode
    # them in the function name (e.g. filter_red_cube, relate_left_of) and never use value_inputs.
    if any(step.get("value_inputs") for step in program):
        return False
    for step in program:
        fn = str(step.get("function", ""))
        if fn.startswith("relate_") or fn.startswith("filter_") or fn in spatial_ops:
            return True
    return False


def _parse_compound_filter(fn: str) -> Dict[str, str]:
    if not fn.startswith("filter_"):
        raise ValueError(f"Not a filter step: {fn}")
    tokens = fn[len("filter_") :].split("_")
    filters: Dict[str, str] = {}
    for tok in tokens:
        t = tok.lower()
        if t == "grey":
            t = "gray"
        if t in SIZES:
            filters["size"] = t
        elif t in COLORS:
            filters["color"] = t
        elif t in CLEVR_SHAPES:
            filters["shape"] = t
        elif t in MATERIALS:
            filters["material"] = t
    if not filters:
        raise ValueError(f"Could not parse compound filter: {fn}")
    return filters


def _unique_pool(pool: Set[str], idx: Dict[str, dict]) -> Set[str]:
    if not pool:
        return set()
    if len(pool) == 1:
        return set(pool)
    ranked = sorted(
        pool,
        key=lambda n: (
            -float(idx[n].get("confidence", {}).get("existence", 0.5)),
            float((idx[n].get("bbox") or [0, 0, 0, 0])[1]),
            float((idx[n].get("bbox") or [0, 0, 0, 0])[0]),
            n,
        ),
    )
    return {ranked[0]}


def _relate_neighbors(graph: dict, anchor: Set[str], relation: str) -> Set[str]:
    rel = relation.replace("in_front_of", "front_of")
    if rel == "occludes":
        out: Set[str] = set()
        for edge in graph.get("edges", []):
            if edge.get("relation") == "occluded_by" and edge["target"] in anchor:
                out.add(edge["source"])
        return out
    neighbors, _, _ = query_relation_neighbors(graph, anchor, rel, prefer_single=False)
    return neighbors


def _short_label(node: dict) -> str:
    return f"{node.get('color', 'unknown')} {node.get('shape', 'unknown')}"


def _format_labels(pool: Set[str], idx: Dict[str, dict]) -> str:
    if not pool:
        return "none"
    labels = sorted(_short_label(idx[n]) for n in pool if n in idx)
    return "; ".join(labels)


def _format_label_single(pool: Set[str], idx: Dict[str, dict]) -> str:
    if not pool:
        return "none"
    labels = sorted(_short_label(idx[n]) for n in pool if n in idx)
    return labels[0] if labels else "none"


def _occlusion_count_by_occluder(graph: dict) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for edge in graph.get("edges", []):
        if edge.get("relation") != "occluded_by":
            continue
        occluder = edge.get("target")
        if occluder:
            counts[occluder] = counts.get(occluder, 0) + 1
    return counts


def _most_occluded_node(graph: dict, idx: Dict[str, dict]) -> Set[str]:
    occ_count: Dict[str, int] = {}
    for edge in graph.get("edges", []):
        if edge.get("relation") != "occluded_by":
            continue
        src = edge.get("source")
        if src:
            occ_count[src] = occ_count.get(src, 0) + 1
    if not occ_count:
        return set()
    best = max(occ_count.values())
    return {n for n, c in occ_count.items() if c == best}


def _visibility_gained_on_removal(graph: dict, subject_ids: Set[str]) -> Set[str]:
    """Objects no longer occluded when subject occluder(s) are removed."""
    if not subject_ids:
        return set()
    gained: Set[str] = set()
    for edge in graph.get("edges", []):
        if edge.get("relation") != "occluded_by":
            continue
        if edge.get("target") in subject_ids:
            gained.add(edge["source"])
    return gained


def execute_spatial_program(
    scene_graph: dict,
    program: List[dict],
    *,
    trace=None,
) -> Any:
    """Run a sequential spatial program (no ``inputs`` array)."""
    idx = build_node_index(scene_graph)
    current: Any = {n["id"] for n in scene_graph.get("nodes", [])}
    removal_subject: Set[str] = set()

    for step in program:
        fn = step["function"]

        if fn == "scene":
            current = {n["id"] for n in scene_graph.get("nodes", [])}
        elif fn.startswith("filter_"):
            filters = _parse_compound_filter(fn)
            pool = current if isinstance(current, set) else set()
            current = filter_nodes(scene_graph, filters) & pool
        elif fn == "unique":
            current = _unique_pool(current, idx)
        elif fn.startswith("relate_"):
            rel = fn.replace("relate_", "")
            anchor = current if isinstance(current, set) else set()
            current = _relate_neighbors(scene_graph, anchor, rel)
        elif fn == "counterfactual_remove":
            removal_subject = current if isinstance(current, set) else set()
            current = removal_subject
        elif fn == "query_visibility_gained":
            pool = _visibility_gained_on_removal(scene_graph, removal_subject)
            current = _format_labels(pool, idx)
        elif fn == "query_visibility_gained_single":
            pool = _visibility_gained_on_removal(scene_graph, removal_subject)
            current = _format_label_single(pool, idx)
        elif fn == "count_visibility_gained":
            current = len(_visibility_gained_on_removal(scene_graph, removal_subject))
        elif fn == "exist_visibility_gained":
            current = len(_visibility_gained_on_removal(scene_graph, removal_subject)) > 0
        elif fn == "query_most_occluded":
            current = _format_label_single(_most_occluded_node(scene_graph, idx), idx)
        elif fn == "count_scene_occluded":
            occluded = {
                e["source"]
                for e in scene_graph.get("edges", [])
                if e.get("relation") == "occluded_by"
            }
            current = len(occluded)
        elif fn == "query_label":
            current = _format_labels(current, idx)
        elif fn == "query_label_single":
            current = _format_label_single(current if isinstance(current, set) else set(), idx)
        elif fn == "count":
            current = len(current) if isinstance(current, set) else int(current)
        elif fn == "exist":
            current = len(current) > 0 if isinstance(current, set) else bool(current)
        else:
            raise ValueError(f"Unsupported spatial program step: {fn}")

        if trace is not None and hasattr(trace, "add"):
            trace.add(fn, str(current)[:200])

    return current


def spatial_program_str(program: List[dict]) -> str:
    return " -> ".join(s["function"] for s in program)
