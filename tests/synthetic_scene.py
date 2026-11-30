"""Small synthetic CLEVR-like scene graphs for data-free unit tests.

Coordinates follow the scene-graph convention used by the pipeline: x grows to the right and z
grows with depth (smaller z = nearer the camera).
"""

from __future__ import annotations

import copy

from graphspar3d.psg3d.graph.relation_recompute import recompute_spatial_edges

#            id       size     color    shape       material  centroid (x, y, z)       bbox (x0, y0, x1, y1)
_OBJECTS = [
    ("obj_00", "large", "red", "cube", "rubber", (-0.30, 0.05, 0.40), (60, 150, 140, 230)),
    ("obj_01", "small", "yellow", "sphere", "rubber", (-0.05, 0.03, 0.70), (200, 120, 240, 160)),
    ("obj_02", "large", "blue", "cylinder", "metal", (0.20, 0.05, 0.55), (300, 130, 370, 210)),
    ("obj_03", "small", "yellow", "cube", "metal", (0.10, 0.03, 0.90), (250, 100, 280, 130)),
]


def make_nodes() -> list[dict]:
    """Return node dicts with attributes, geometry and confidences."""
    nodes = []
    for oid, size, color, shape, material, centroid, bbox in _OBJECTS:
        nodes.append({
            "id": oid,
            "label": f"{size} {color} {shape}",
            "size": size,
            "color": color,
            "shape": shape,
            "material": material,
            "centroid": list(centroid),
            "extent": [0.1, 0.1, 0.1],
            "bbox": list(bbox),
            "visibility": 1.0,
            "confidence": {"existence": 0.95, "geometry": 0.9},
        })
    return nodes


def make_graph() -> dict:
    """Scene graph with dense directional edges rebuilt by the release code."""
    graph = {"nodes": make_nodes(), "edges": []}
    return recompute_spatial_edges(graph)


def copy_graph(graph: dict) -> dict:
    return copy.deepcopy(graph)
