"""Scene-graph node identity harmonization (equal-count mismatch fixes)."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Literal, Optional, Tuple

logger = logging.getLogger(__name__)

NodeOrderStrategy = Literal["cy_cx", "cx_cy", "depth_x", "stable_id"]
_DEFAULT_STRATEGY: NodeOrderStrategy = "stable_id"


def _canonical_label(node: dict) -> str:
    size = str(node.get("size") or "large").lower()
    color = str(node.get("color") or node.get("color_prediction") or "unknown").lower()
    shape = str(node.get("shape") or "cube").lower()
    if color == "grey":
        color = "gray"
    parts = [p for p in (size, color, shape) if p and p != "unknown"]
    return " ".join(parts) if parts else str(node.get("label", "object"))


def harmonize_node_fields(node: dict) -> dict:
    """Ensure label, size, color, shape fields are mutually consistent."""
    color = str(node.get("color") or node.get("color_prediction") or "unknown").lower()
    if color == "grey":
        color = "gray"
    shape = str(node.get("shape") or "cube").lower()
    size = str(node.get("size") or node.get("size_prediction") or "").lower()
    if size not in ("small", "large"):
        label_tokens = str(node.get("label", "")).lower().split()
        size = "small" if "small" in label_tokens else "large"

    label = _canonical_label({**node, "size": size, "color": color, "shape": shape})
    node["label"] = label
    node["color"] = color
    node["shape"] = shape
    node["size"] = size
    if node.get("color_prediction"):
        node["color_prediction"] = color
    if node.get("size_prediction"):
        node["size_prediction"] = size
    return node


def harmonize_scene_graph(graph: dict) -> dict:
    """Apply per-node field sync; returns same dict."""
    nodes = graph.get("nodes", [])
    fixes = 0
    for node in nodes:
        before = node.get("label")
        harmonize_node_fields(node)
        if node.get("label") != before:
            fixes += 1
    graph["nodes"] = nodes
    graph.setdefault("metadata", {})["identity_harmonized"] = fixes
    if fixes:
        logger.info("[node_identity] harmonized %d node labels", fixes)
    return graph


def _bbox_center(node: dict) -> Tuple[float, float]:
    bb = node.get("bbox") or [0, 0, 0, 0]
    cy = (float(bb[1]) + float(bb[3])) / 2.0
    cx = (float(bb[0]) + float(bb[2])) / 2.0
    return cx, cy


def _node_depth(node: dict) -> float:
    """Smaller depth = nearer camera (CLEVR pixel_coords[2] convention)."""
    centroid = node.get("centroid")
    if isinstance(centroid, (list, tuple)) and len(centroid) >= 3:
        return float(centroid[2])
    z = node.get("z")
    if z is not None:
        return float(z)
    _, cy = _bbox_center(node)
    return cy


def _stable_id_rank(node_id: str) -> Tuple[int, str]:
    m = re.match(r"obj_(\d+)", str(node_id))
    return (int(m.group(1)) if m else 10_000, str(node_id))


def _node_sort_key(node: dict, strategy: NodeOrderStrategy) -> Tuple:
    cx, cy = _bbox_center(node)
    stable = _stable_id_rank(node.get("id", ""))
    if strategy == "cx_cy":
        return (cx, cy, stable)
    if strategy == "depth_x":
        return (_node_depth(node), cx, cy, stable)
    if strategy == "stable_id":
        return (stable[0], stable[1])
    # cy_cx — legacy default (top-to-bottom, then left-to-right)
    return (cy, cx, stable)


def expected_node_ids(n: int) -> List[str]:
    return [f"obj_{i:02d}" for i in range(n)]


def needs_contiguous_renumber(graph: dict) -> bool:
    """True when node ids are not exactly obj_00..obj_{n-1}."""
    nodes = graph.get("nodes", [])
    if not nodes:
        return False
    actual = sorted(n["id"] for n in nodes if n.get("id"))
    return actual != expected_node_ids(len(nodes))


def renumber_nodes(
    graph: dict,
    *,
    strategy: NodeOrderStrategy = _DEFAULT_STRATEGY,
) -> Tuple[dict, Dict[str, str]]:
    """
    Renumber node ids to contiguous obj_00..obj_{n-1} using a deterministic sort.

    After background/phantom filtering, SAM mask ids often start at obj_01
    (obj_00 removed) which breaks executor scene-step identity checks against GT.

    Returns (graph, old_to_new_id map). Edges are remapped.
    """
    nodes = list(graph.get("nodes", []))
    if not nodes:
        return graph, {}

    ordered = sorted(nodes, key=lambda n: _node_sort_key(n, strategy))
    id_map: Dict[str, str] = {}
    for i, node in enumerate(ordered):
        old_id = node["id"]
        new_id = f"obj_{i:02d}"
        id_map[old_id] = new_id
        node["id"] = new_id

    new_edges = []
    for edge in graph.get("edges", []):
        new_edges.append({
            **edge,
            "source": id_map.get(edge.get("source"), edge.get("source")),
            "target": id_map.get(edge.get("target"), edge.get("target")),
        })

    graph["nodes"] = ordered
    graph["edges"] = new_edges
    meta = graph.setdefault("metadata", {})
    meta["node_renumbered"] = True
    meta["node_order_strategy"] = strategy
    return graph, id_map


def renumber_nodes_by_position(graph: dict) -> Tuple[dict, Dict[str, str]]:
    """Backward-compatible alias; uses stable_id ordering (best GT index alignment on n500)."""
    return renumber_nodes(graph, strategy=_DEFAULT_STRATEGY)


def renumber_pipeline_objects(
    objects_3d: Dict[str, dict],
    attributes: List[dict],
    masks: Optional[List[dict]] = None,
    *,
    strategy: NodeOrderStrategy = _DEFAULT_STRATEGY,
) -> Tuple[Dict[str, dict], List[dict], List[dict], Dict[str, str]]:
    """
    Renumber objects_3d keys and linked attributes/masks to contiguous obj_00..obj_{n-1}.

    Call after background/phantom removal so downstream stages never see gaps like obj_01..obj_N.
    """
    masks = list(masks or [])
    if not objects_3d:
        return objects_3d, attributes, masks, {}

    nodes = []
    for oid, obj in objects_3d.items():
        attr = next((a for a in attributes if a.get("id") == oid), {})
        bb = obj.get("bbox") or attr.get("bbox") or [0, 0, 0, 0]
        nodes.append({
            "id": oid,
            "bbox": bb,
            "centroid": obj.get("centroid"),
            "z": obj.get("z"),
        })
    graph_stub = {"nodes": nodes, "edges": []}
    _, id_map = renumber_nodes(graph_stub, strategy=strategy)

    new_objects = {}
    for old_id, obj in objects_3d.items():
        new_id = id_map.get(old_id, old_id)
        rec = dict(obj)
        rec["id"] = new_id
        new_objects[new_id] = rec

    new_attrs = []
    for attr in attributes:
        old_id = attr.get("id")
        new_id = id_map.get(old_id, old_id)
        new_attrs.append({**attr, "id": new_id})

    new_masks = []
    for mask in masks:
        old_id = mask.get("id")
        new_id = id_map.get(old_id, old_id)
        new_masks.append({**mask, "id": new_id})

    return new_objects, new_attrs, new_masks, id_map


def remap_shape_debug(shape_debug: dict, id_map: Dict[str, str]) -> dict:
    """Remap shape_debug object ids after filter removal / contiguous renumber."""
    if not id_map:
        return shape_debug
    remapped = []
    for entry in shape_debug.get("objects", []):
        old_id = entry.get("id")
        if old_id not in id_map:
            continue
        remapped.append({**entry, "id": id_map[old_id]})
    remapped.sort(key=lambda e: _stable_id_rank(e.get("id", "")))
    return {**shape_debug, "objects": remapped, "num_objects": len(remapped)}


def apply_node_harmonization(
    graph: dict,
    *,
    strategy: NodeOrderStrategy = _DEFAULT_STRATEGY,
    force: bool = False,
) -> dict:
    """Harmonize labels and ensure contiguous obj_00..obj_{n-1} ids."""
    graph = harmonize_scene_graph(graph)
    if force or needs_contiguous_renumber(graph):
        graph, _ = renumber_nodes(graph, strategy=strategy)
    return graph
