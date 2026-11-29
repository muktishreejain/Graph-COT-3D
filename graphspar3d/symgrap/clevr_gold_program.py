"""Execute CLEVR gold functional programs (step interpreter)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from graphspar3d.core.scene_graph_io import build_node_index, get_attribute, query_relation_neighbors
from graphspar3d.symgrap.graph_executor import GraphExecutor
from graphspar3d.symgrap.query_parser import QueryNode, ast_to_program_str

CLEVR_RELATION_MAP = {
    "left": "left_of",
    "right": "right_of",
    "front": "front_of",
    "behind": "behind",
}


def clevr_program_to_ast(program: List[dict]) -> QueryNode:
    """Best-effort AST for logging (gold programs with post-relate filters are approximate)."""
    compiled: Dict[int, QueryNode] = {}

    def _step(idx: int) -> QueryNode:
        if idx in compiled:
            return compiled[idx]
        step = program[idx]
        fn = step["function"]
        inputs = step.get("inputs", [])
        values = step.get("value_inputs", [])
        children = [_step(i) for i in inputs]

        if fn == "scene":
            node = QueryNode(op="scene")
        elif fn.startswith("filter_"):
            attr = fn.replace("filter_", "")
            filt = QueryNode(op="filter", params={attr: values[0]})
            node = QueryNode(op="and", children=[children[0], filt]) if children else filt
        elif fn == "unique":
            node = QueryNode(op="unique", children=[children[0]])
        elif fn.startswith("same_"):
            attr = fn.replace("same_", "")
            node = QueryNode(
                op="same_attribute",
                params={"attribute": attr, "exclude_anchor": True},
                children=[children[0]],
            )
        elif fn == "relate":
            rel = CLEVR_RELATION_MAP.get(values[0], values[0])
            node = QueryNode(op="relate", params={"relation": rel}, children=[children[0], QueryNode(op="filter", params={})])
        elif fn.startswith("query_"):
            node = QueryNode(op="query_attribute", params={"attribute": fn.replace("query_", "")}, children=[children[0]])
        elif fn == "count":
            node = QueryNode(op="count", children=[children[0]])
        elif fn == "exist":
            node = QueryNode(op="exist", children=[children[0]])
        elif fn == "union":
            node = QueryNode(op="or", children=children)
        elif fn == "intersect":
            node = QueryNode(op="and", children=children)
        elif fn.startswith("equal_") and fn != "equal_integer":
            attr = fn.replace("equal_", "")
            node = QueryNode(op="compare", params={"attribute": attr, "same": True}, children=children)
        elif fn == "equal_integer":
            node = QueryNode(op="equal_integer", children=children)
        elif fn == "greater_than":
            node = QueryNode(op="greater_than", children=children)
        elif fn == "less_than":
            node = QueryNode(op="less_than", children=children)
        else:
            node = QueryNode(op="filter", params={"unknown_fn": fn})
        compiled[idx] = node
        return node

    return _step(len(program) - 1)


def execute_clevr_gold_program(
    scene_graph: dict,
    program: List[dict],
    *,
    trace=None,
) -> Any:
    """Interpret CLEVR gold program step-by-step on a scene graph."""
    from graphspar3d.symgrap.spatial_program import execute_spatial_program, is_spatial_program

    if is_spatial_program(program):
        return execute_spatial_program(scene_graph, program, trace=trace)

    executor = GraphExecutor(scene_graph, trace=trace)
    idx = executor.node_index
    graph = scene_graph
    results: Dict[int, Any] = {}

    def _pool(step_idx: int) -> set:
        ins = program[step_idx].get("inputs", [])
        if not ins:
            return {n["id"] for n in graph.get("nodes", [])}
        val = results[ins[0]]
        return val if isinstance(val, set) else set()

    for step_idx, step in enumerate(program):
        fn = step["function"]
        ins = [results[i] for i in step.get("inputs", [])]
        vals = step.get("value_inputs", [])

        if fn == "scene":
            out: Any = {n["id"] for n in graph.get("nodes", [])}
        elif fn.startswith("filter_"):
            attr = fn.replace("filter_", "")
            pool = ins[0] if ins else {n["id"] for n in graph.get("nodes", [])}
            out = {
                nid for nid in pool
                if nid in idx and get_attribute(idx[nid], attr) == vals[0]
            }
        elif fn == "unique":
            pool = ins[0]
            if not pool:
                out = set()
            elif len(pool) == 1:
                out = pool
            else:
                executor.ambiguous_referent = True
                ranked = sorted(pool, key=lambda n: float(idx[n].get("confidence", {}).get("existence", 0.5)), reverse=True)
                out = {ranked[0]}
        elif fn == "relate":
            rel = CLEVR_RELATION_MAP.get(vals[0], vals[0].replace("in_front", "front_of"))
            anchor = ins[0]
            neighbors: set = set()
            for aid in anchor:
                nbrs, _, _ = query_relation_neighbors(graph, {aid}, rel, prefer_single=False)
                neighbors |= nbrs
            out = neighbors
        elif fn.startswith("same_"):
            attr = fn.replace("same_", "")
            anchor = ins[0]
            if not anchor:
                out = set()
            else:
                anchor_val = get_attribute(idx[next(iter(anchor))], attr)
                out = {
                    nid for nid in idx
                    if get_attribute(idx[nid], attr) == anchor_val
                } - anchor
        elif fn.startswith("query_"):
            attr = fn.replace("query_", "")
            pool = ins[0]
            out = get_attribute(idx[next(iter(pool))], attr) if pool else "unknown"
        elif fn == "count":
            out = len(ins[0])
        elif fn == "exist":
            out = len(ins[0]) > 0
        elif fn == "union":
            out = ins[0] | ins[1]
        elif fn == "intersect":
            out = ins[0] & ins[1]
        elif fn == "equal_integer":
            out = int(ins[0]) == int(ins[1])
        elif fn == "greater_than":
            out = int(ins[0]) > int(ins[1])
        elif fn == "less_than":
            out = int(ins[0]) < int(ins[1])
        elif fn in ("equal_color", "equal_shape", "equal_size", "equal_material"):
            out = ins[0] == ins[1]
        else:
            raise ValueError(f"Unsupported CLEVR function: {fn}")

        results[step_idx] = out

    return results[len(program) - 1]


def execute_clevr_gold_program_traced(
    scene_graph: dict,
    program: List[dict],
) -> Tuple[Any, List[str]]:
    """Like execute_clevr_gold_program but return (final, step log lines)."""
    from graphspar3d.core.scene_graph_io import node_label

    idx = build_node_index(scene_graph)
    graph = scene_graph
    results: Dict[int, Any] = {}
    lines: List[str] = []

    for step_idx, step in enumerate(program):
        fn = step["function"]
        ins = [results[i] for i in step.get("inputs", [])]
        vals = step.get("value_inputs", [])

        if fn == "scene":
            out: Any = {n["id"] for n in graph.get("nodes", [])}
        elif fn.startswith("filter_"):
            attr = fn.replace("filter_", "")
            pool = ins[0] if ins else {n["id"] for n in graph.get("nodes", [])}
            out = {nid for nid in pool if nid in idx and get_attribute(idx[nid], attr) == vals[0]}
        elif fn == "unique":
            pool = ins[0]
            if not pool:
                out = set()
            elif len(pool) == 1:
                out = pool
            else:
                ranked = sorted(pool, key=lambda n: float(idx[n].get("confidence", {}).get("existence", 0.5)), reverse=True)
                out = {ranked[0]}
                lines.append(f"  [{step_idx}] unique AMBIGUOUS {len(pool)} candidates → picked {node_label(idx[ranked[0]])}")
        elif fn == "relate":
            rel = CLEVR_RELATION_MAP.get(vals[0], vals[0])
            anchor = ins[0]
            neighbors: set = set()
            mode = ""
            for aid in anchor:
                nbrs, _, mode = query_relation_neighbors(graph, {aid}, rel, prefer_single=False)
                neighbors |= nbrs
            out = neighbors
            alab = node_label(idx[next(iter(anchor))]) if anchor else "?"
            nlabs = [node_label(idx[n]) for n in sorted(neighbors) if n in idx][:5]
            lines.append(f"  [{step_idx}] relate({vals[0]}→{rel}) anchor={alab} → {len(neighbors)} nbrs {nlabs} [{mode}]")
        elif fn.startswith("same_"):
            attr = fn.replace("same_", "")
            anchor = ins[0]
            if not anchor:
                out = set()
            else:
                anchor_val = get_attribute(idx[next(iter(anchor))], attr)
                out = {nid for nid in idx if get_attribute(idx[nid], attr) == anchor_val} - anchor
            lines.append(f"  [{step_idx}] {fn} anchor_val={get_attribute(idx[next(iter(anchor))], attr) if anchor else '?'} → {len(out)} others")
        elif fn.startswith("query_"):
            attr = fn.replace("query_", "")
            pool = ins[0]
            out = get_attribute(idx[next(iter(pool))], attr) if pool else "unknown"
        elif fn == "count":
            out = len(ins[0])
        elif fn == "exist":
            out = len(ins[0]) > 0
        elif fn == "union":
            out = ins[0] | ins[1]
            lines.append(f"  [{step_idx}] union → {len(out)}")
        elif fn == "intersect":
            out = ins[0] & ins[1]
        elif fn == "equal_integer":
            out = int(ins[0]) == int(ins[1])
        elif fn == "greater_than":
            out = int(ins[0]) > int(ins[1])
        elif fn == "less_than":
            out = int(ins[0]) < int(ins[1])
        elif fn in ("equal_color", "equal_shape", "equal_size", "equal_material"):
            out = ins[0] == ins[1]
        else:
            raise ValueError(f"Unsupported CLEVR function: {fn}")

        results[step_idx] = out
        if fn not in ("relate", "same_color", "same_shape", "same_size", "same_material", "unique", "union") or fn.startswith("filter"):
            if isinstance(out, set):
                labs = [node_label(idx[n]) for n in sorted(out) if n in idx][:6]
                lines.append(f"  [{step_idx}] {fn}{vals} → {len(out)} {labs}")
            elif fn not in ("relate",):
                lines.append(f"  [{step_idx}] {fn}{vals} → {out!r}")

    return results[len(program) - 1], lines


def gold_program_str(program: List[dict]) -> str:
    return ast_to_program_str(clevr_program_to_ast(program))
