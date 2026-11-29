"""
test_stage_06_scene_graph.py — 3D Scene Graph Gate Test (Stage 6)
==================================================================
Gate criteria:
    ✓  scene_graph.json written and valid JSON
    ✓  graph.png written
    ✓  num_nodes == number of objects in objects_3d.json
    ✓  Every node has: id, label, color, shape, material, centroid, extent, visibility, bbox
    ✓  Every edge has: source, target, relation, features dict
    ✓  Relations are from the allowed vocab
    ✓  Edge features contain all required keys

Usage:
    conda activate final_full_pipeline
    cd FINAL_FULL_PIPELINE
    python experiments/gates/test_stage_05.py --objects_3d outputs/.../objects_3d.json
                                     --stage2_dir  outputs/.../02_segmentation
                                     --image       path/to/image.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

ALLOWED_RELATIONS = {"behind", "front_of", "left_of", "right_of", "overlap", "occluded_by", "near"}
REQUIRED_EDGE_FEATURES = {"distance", "depth_difference", "overlap_ratio", "occlusion_score", "relative_angle"}
REQUIRED_NODE_FIELDS   = {"id", "label", "color", "shape", "material", "centroid", "extent", "visibility", "bbox"}


def _run_relation_overwrite_regression_check() -> None:
    """
    C-1 regression:
      Ensure multiple relations for the same node pair are preserved (not overwritten).
    """
    from graphspar3d.psg3d.graph.scene_graph_builder import SceneGraphBuilder

    builder = SceneGraphBuilder(
        depth_threshold=0.01,
        lateral_threshold=0.01,
        overlap_iou_threshold=0.0,
        occlusion_iou_threshold=0.0,
        occlusion_depth_threshold=0.01,
    )
    objects_3d = {
        "obj_a": {
            "id": "obj_a",
            "label": "cube",
            "centroid": [0.0, 0.0, 0.0],
            "extent": [0.2, 0.2, 0.2],
            "visibility_estimate": 1.0,
            "bbox": [10, 10, 110, 110],
        },
        "obj_b": {
            "id": "obj_b",
            "label": "sphere",
            "centroid": [0.3, 0.0, 0.3],  # right + behind
            "extent": [0.2, 0.2, 0.2],
            "visibility_estimate": 1.0,
            "bbox": [20, 20, 120, 120],   # overlap
        },
    }
    G = builder.build(objects_3d=objects_3d, clip_embeddings=None, object_crops=None)
    rels_ab = [d["relation"] for u, v, d in G.edges(data=True) if u == "obj_a" and v == "obj_b"]
    assert "behind" in rels_ab and "right_of" in rels_ab, (
        f"FAIL[C-1]: expected behind+right_of for obj_a->obj_b, got {rels_ab}"
    )
    assert len(rels_ab) >= 2, f"FAIL[C-1]: relations were overwritten: {rels_ab}"


def run_test(
    image_path: Path,
    objects_3d_json: Path,
    stage2_dir: Path,
    device: str = "cuda",
) -> bool:
    from graphspar3d.psg3d.uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph

    print(f"\n{'='*60}")
    print(f"  Stage 06 Gate Test — 3D Scene Graph")
    print(f"  Image        : {image_path}")
    print(f"  objects_3d   : {objects_3d_json}")
    print(f"  stage2_dir   : {stage2_dir}")
    print(f"  Device       : {device}")
    print(f"{'='*60}\n")

    _run_relation_overwrite_regression_check()
    print("  ✓  C-1 regression checks passed")

    output_dir = PROJECT_ROOT / "outputs" / "test_stage06_scene_graph"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load objects_3d for node count check
    with open(objects_3d_json) as f:
        objects_data = json.load(f)
    expected_nodes = objects_data["num_objects"]

    attributes_json = objects_3d_json.parent.parent / "03_attributes" / "attributes.json"
    stage = Stage05SceneGraph(device=device)
    G = stage.run(
        objects_3d_json_path=objects_3d_json,
        stage2_output_dir=stage2_dir,
        output_dir=output_dir,
        image_path=image_path,
        attributes_json_path=attributes_json if attributes_json.exists() else None,
    )

    # ── Validate JSON ─────────────────────────────────────────────────────────
    json_path = output_dir / "scene_graph.json"
    assert json_path.exists(), "FAIL: scene_graph.json not written"

    with open(json_path) as f:
        data = json.load(f)

    schema_path = PROJECT_ROOT / "docs" / "schemas" / "scene_graph.schema.json"
    with open(schema_path) as f:
        schema = json.load(f)
    jsonschema.validate(instance=data, schema=schema)

    assert "nodes" in data, "FAIL: 'nodes' key missing"
    assert "edges" in data, "FAIL: 'edges' key missing"
    assert "num_nodes" in data and "num_edges" in data, "FAIL: count keys missing"
    assert data["num_nodes"] == len(data["nodes"]),  "FAIL: node count mismatch"
    assert data["num_edges"] == len(data["edges"]),  "FAIL: edge count mismatch"
    assert data["num_nodes"] == expected_nodes, (
        f"FAIL: expected {expected_nodes} nodes, got {data['num_nodes']}"
    )

    for node in data["nodes"]:
        missing = REQUIRED_NODE_FIELDS - set(node.keys())
        assert not missing, f"FAIL: node {node.get('id','?')} missing fields: {missing}"
        assert len(node["centroid"]) == 3, f"FAIL: centroid must have 3 values: {node['centroid']}"
        assert len(node["extent"]) == 3,   f"FAIL: extent must have 3 values: {node['extent']}"

    for edge in data["edges"]:
        assert "relation" in edge, f"FAIL: 'relation' missing in edge {edge}"
        assert edge["relation"] in ALLOWED_RELATIONS, (
            f"FAIL: unknown relation '{edge['relation']}'"
        )
        feats = edge.get("features", {})
        missing_feats = REQUIRED_EDGE_FEATURES - set(feats.keys())
        assert not missing_feats, f"FAIL: edge missing features: {missing_feats}"

    # ── Validate graph.png ────────────────────────────────────────────────────
    graph_png = output_dir / "graph.png"
    assert graph_png.exists(), "FAIL: graph.png not written"

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"  scene_graph.json : {json_path}")
    print(f"  schema          : {schema_path}")
    print(f"  Nodes            : {data['num_nodes']}")
    print(f"  Edges            : {data['num_edges']}")
    print(f"  graph.png        : {graph_png}")
    print()
    print("  Node summary:")
    for node in data["nodes"]:
        print(f"    {node['id']} | {node['label']} | color={node['color']} | "
              f"shape={node['shape']} | material={node['material']}")
    print()
    if data["edges"]:
        print("  Edge summary:")
        for edge in data["edges"][:10]:
            print(f"    {edge['source']} --[{edge['relation']}]--> {edge['target']}")
        if len(data["edges"]) > 10:
            print(f"    … and {len(data['edges']) - 10} more")
    else:
        print("  No edges (single object or spatial thresholds too tight).")
    print()
    print("  ✓  Stage 06 PASSED")
    return True


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    p = argparse.ArgumentParser(description="Stage 05 gate test")
    p.add_argument("--image",       required=True)
    p.add_argument("--objects_3d",  required=True, help="Path to objects_3d.json from Stage 4.")
    p.add_argument("--stage2_dir",  required=True, help="Stage 2 output directory (contains masks/).")
    p.add_argument("--device",      default="cuda")
    args = p.parse_args()
    ok = run_test(Path(args.image), Path(args.objects_3d), Path(args.stage2_dir), args.device)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
