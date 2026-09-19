"""Stage 7 integration tests: OrdSpaR wired into pipeline/stage05_scene_graph.py
and graph/relation_recompute.py's counterfactual dispatch.

Uses a stub DINOv2 encoder (duck-typed: .embed_dim / .encode_crop()) rather
than the real frozen model, so these tests don't require a downloaded
DINOv2 checkpoint — the wiring under test is pipeline plumbing, not
DINOv2 itself (already covered by the existing perception test suite)."""

from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from core.scene_graph_io import build_node_index, node_matches_filters
from counterfactual.scene_mutation import move_node
from graph.relation_recompute import OrdSpaRRecomputeContext, recompute_spatial_edges
from ordspar.model import OrdSpaRSceneGraphModel
from ordspar.pipeline_adapter import build_object_feature_bundles, dict_to_networkx
from ordspar.symbolic_decoder import SymbolicDecoder
from uncertainty.pipeline.stage05_scene_graph import Stage05SceneGraph


class _StubDinov2Encoder:
    """Duck-typed stand-in for models.dinov2_encoder.Dinov2Encoder — no
    checkpoint, no torch model, just a deterministic fake embedding."""

    embed_dim = 768

    def encode_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        rng = np.random.RandomState(int(crop_rgb.sum()) % (2**31))
        return rng.randn(self.embed_dim).astype(np.float32)


def _write_scene_fixture(tmp_path, num_objects=3):
    """Writes objects_3d.json + masks.json + crop PNGs matching the real
    on-disk schema (objects_3d.json's 'objects' key is a DICT keyed by id,
    per Stage04MaskProjection.save_outputs — not a list)."""
    masks_dir = tmp_path / "01_masks"
    crops_dir = masks_dir / "masks" / "crops"
    crops_dir.mkdir(parents=True)

    objects = {}
    masks = []
    for i in range(num_objects):
        oid = f"obj_{i}"
        objects[oid] = {
            "id": oid,
            "label": "object",
            "centroid": [float(i), 0.0, float(i) * 0.7],
            "extent": [0.5, 0.5, 0.5],
            "visibility_estimate": 0.9,
            "num_points": 800,
            "bbox": [i * 40.0, i * 30.0, i * 40.0 + 50, i * 30.0 + 50],
            "fallback_used": False,
            "geometry_reliability": 0.95,
            "depth_std": 0.02,
            "scale_is_metric": False,
        }
        masks.append({
            "id": oid, "mask_area": 1500, "area": 1500,
            "bbox": objects[oid]["bbox"], "sam_score": 0.92,
            "mask_path": "", "crop_path": f"masks/crops/{oid}_crop.png", "label": "object",
        })
        if i < num_objects - 1:  # leave one object's crop missing to exercise the fallback path
            Image.new("RGB", (32, 32), color=(10 * i, 20 * i, 30 * i)).save(crops_dir / f"{oid}_crop.png")

    objects_3d_path = tmp_path / "objects_3d.json"
    objects_3d_path.write_text(json.dumps({"objects": objects}), encoding="utf-8")
    (masks_dir / "masks.json").write_text(
        json.dumps({"masks": masks, "image_size": [200, 150]}), encoding="utf-8"
    )
    return objects_3d_path, masks_dir, objects


# ── build_object_feature_bundles: regression test for the dict-vs-list bug ──


def test_build_object_feature_bundles_handles_dict_keyed_objects_3d(tmp_path):
    objects_3d_path, masks_dir, objects = _write_scene_fixture(tmp_path)
    with open(objects_3d_path) as f:
        objects_3d = json.load(f)["objects"]
    assert isinstance(objects_3d, dict)  # confirms the real on-disk shape

    bundles = build_object_feature_bundles(objects_3d, masks_dir, _StubDinov2Encoder())
    assert len(bundles) == 3
    ids = {b.object_id for b in bundles}
    assert ids == {"obj_0", "obj_1", "obj_2"}
    # object with a real crop got a nonzero DINO feature; the missing-crop
    # object (obj_2) falls back to zeros
    by_id = {b.object_id: b for b in bundles}
    assert not np.allclose(by_id["obj_0"].dino_feature, 0.0)
    assert np.allclose(by_id["obj_2"].dino_feature, 0.0)


# ── dict_to_networkx round trip ──────────────────────────────────────────────


def test_dict_to_networkx_round_trip():
    graph_dict = {
        "nodes": [{"id": "obj_0", "label": "x", "centroid": [0, 0, 0]}, {"id": "obj_1", "label": "y", "centroid": [1, 0, 0]}],
        "edges": [{"source": "obj_0", "target": "obj_1", "relation": "left_of", "confidence": 0.8, "features": {"distance": 1.0}}],
    }
    g = dict_to_networkx(graph_dict)
    assert g.number_of_nodes() == 2
    assert g.number_of_edges() == 1
    assert g.nodes["obj_0"]["label"] == "x"
    edge_data = list(g.edges(data=True))[0]
    assert edge_data[2]["relation"] == "left_of"
    assert edge_data[2]["distance"] == 1.0


# ── Stage05SceneGraph(backend="ordspar") end-to-end ─────────────────────────


def test_stage05_ordspar_backend_end_to_end(tmp_path):
    objects_3d_path, masks_dir, _ = _write_scene_fixture(tmp_path, num_objects=3)

    stage = Stage05SceneGraph(backend="ordspar")
    # Inject stub/untrained components directly, bypassing load_model()'s
    # real-checkpoint dependency (this test exercises pipeline wiring, not
    # DINOv2 weight loading or a trained OrdSpaR checkpoint).
    torch.manual_seed(0)
    stage._ordspar_model = OrdSpaRSceneGraphModel().eval()
    stage._ordspar_decoder = SymbolicDecoder()
    stage._dinov2_encoder = _StubDinov2Encoder()

    output_dir = tmp_path / "05_scene_graph"
    G = stage.run(
        objects_3d_json_path=objects_3d_path,
        masks_dir=masks_dir,
        output_dir=output_dir,
        image_path=tmp_path / "scene.png",
        skip_visualization=True,
    )
    assert G.number_of_nodes() == 3

    scene_graph_json = output_dir / "scene_graph.json"
    assert scene_graph_json.exists()
    graph_dict = json.loads(scene_graph_json.read_text(encoding="utf-8"))
    assert graph_dict["num_nodes"] == 3

    # the same executor schema layer the heuristic backend's output must satisfy
    node_index = build_node_index(graph_dict)
    assert len(node_index) == 3
    for node in graph_dict["nodes"]:
        assert node_matches_filters(node, {"shape": node["shape"]})

    assert (output_dir / "occlusion_report.json").exists()
    assert (output_dir / "graph_consistency_report.json").exists()
    assert (output_dir / "uncertainty_report.json").exists()


def test_stage05_default_backend_is_heuristic_and_unaffected():
    """No behavior change for existing callers that don't pass backend=."""
    stage = Stage05SceneGraph(depth_threshold=0.05, lateral_threshold=0.05)
    assert stage.backend == "heuristic"
    assert stage._ordspar_model is None
    stage.load_model()  # no-op for heuristic backend, must not raise
    stage.unload_model()


# ── OrdSpaR-aware counterfactual recompute dispatch ─────────────────────────


def test_recompute_spatial_edges_ordspar_dispatch(tmp_path):
    objects_3d_path, masks_dir, _ = _write_scene_fixture(tmp_path, num_objects=2)
    with open(objects_3d_path) as f:
        objects_3d = json.load(f)["objects"]

    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel().eval()
    bundles = build_object_feature_bundles(objects_3d, masks_dir, _StubDinov2Encoder())
    bundles_by_id = {b.object_id: b for b in bundles}

    decoder = SymbolicDecoder()
    with torch.no_grad():
        graph_dict = model.infer_scene_graph(bundles, 200.0, 150.0, decoder)

    ctx = OrdSpaRRecomputeContext(model=model, bundles_by_id=bundles_by_id, image_width=200.0, image_height=150.0)

    moved = move_node(graph_dict, "obj_1", "left_of", "obj_0", ordspar_context=ctx)
    spatial_relations = {"left_of", "right_of", "front_of", "behind"}
    moved_relations = {e["relation"] for e in moved["edges"] if e["relation"] in spatial_relations}
    assert moved_relations  # OrdSpaR recompute produced directional edges
    assert moved["num_edges"] == len(moved["edges"])

    # ordspar_context=None (default) must still take the untouched heuristic path
    heuristic_recomputed = recompute_spatial_edges(graph_dict)
    assert "num_edges" in heuristic_recomputed
