"""Unit tests for ordspar.model — the assembled OrdSpaRSceneGraphModel (Stage 7)."""

from __future__ import annotations

import torch

from ordspar.edge_encoder import build_self_edge_mask
from ordspar.model import OrdSpaRModelConfig, OrdSpaRSceneGraphModel
from ordspar.node_encoder import ObjectFeatureBundle
from ordspar.symbolic_decoder import SymbolicDecoder

REQUIRED_NODE_KEYS = {
    "id", "label", "color", "shape", "material", "centroid", "extent",
    "visibility", "visibility_score", "bbox", "size", "confidence",
}


def _make_bundle(obj_id, centroid, extent, bbox) -> ObjectFeatureBundle:
    return ObjectFeatureBundle(
        object_id=obj_id,
        dino_feature=torch.randn(768).numpy(),
        centroid=centroid,
        extent=extent,
        bbox=bbox,
        mask_area=1200.0,
        depth_std=0.02,
        visibility_ratio=0.9,
        detection_confidence=0.85,
    )


def _make_scene(n=4):
    bundles = [
        _make_bundle(f"obj_{i}", [float(i), 0.0, float(i) * 0.5], [0.5, 0.5, 0.5], [i * 30.0, i * 20.0, i * 30.0 + 40, i * 20.0 + 40])
        for i in range(n)
    ]
    return bundles


def test_model_forward_shapes():
    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel()
    bundles = _make_scene(5)
    out = model(bundles, image_width=320.0, image_height=320.0)
    assert out["ordinal"].shape == (5, 2)
    assert out["visibility"].shape == (5,)
    assert out["attributes"]["shape"].shape[0] == 5
    assert out["occlusion"]["overlap"].shape == (5, 5)
    assert out["edge_mask"].shape == (5, 5)
    assert not out["edge_mask"].diagonal().any()


def test_model_infer_scene_graph_matches_schema():
    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel()
    model.eval()
    decoder = SymbolicDecoder()
    bundles = _make_scene(4)
    with torch.no_grad():
        graph = model.infer_scene_graph(bundles, image_width=320.0, image_height=320.0, decoder=decoder, image_path="img.png")

    assert graph["num_nodes"] == 4
    assert graph["image_path"] == "img.png"
    for node in graph["nodes"]:
        assert REQUIRED_NODE_KEYS <= set(node.keys())
    for edge in graph["edges"]:
        assert edge["source"] != edge["target"]


def test_model_recompute_directional_relations_is_deterministic_given_fixed_weights():
    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel()
    model.eval()
    bundles = _make_scene(3)
    with torch.no_grad():
        edges_a, phi_a = model.recompute_directional_relations(bundles, 320.0, 320.0)
        edges_b, phi_b = model.recompute_directional_relations(bundles, 320.0, 320.0)
    assert edges_a == edges_b
    assert torch.equal(phi_a, phi_b)
    for src, tgt, relation, conf in edges_a:
        assert relation in {"left_of", "right_of", "front_of", "behind"}
        assert src != tgt


def test_model_recompute_reflects_mutated_centroid():
    """Moving one object's centroid must change the recomputed ordinal
    potentials (proving `recompute_directional_relations` actually re-runs
    the graph learner on the mutated geometry, as counterfactual `move_node`
    needs). Note: with untrained random weights and semantic features
    intentionally dominating geometry 192:64 (Stage 2), a geometry
    perturbation is not guaranteed to flip the *discrete* relation — only
    to change the continuous potentials, which is what we assert here."""
    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel()
    model.eval()
    bundles = _make_scene(2)

    with torch.no_grad():
        _, phi_before = model.recompute_directional_relations(bundles, 320.0, 320.0)

    import dataclasses
    mutated = [
        bundles[0],
        dataclasses.replace(bundles[1], centroid=[-50.0, 0.0, bundles[1].centroid[2]]),
    ]
    with torch.no_grad():
        _, phi_after = model.recompute_directional_relations(mutated, 320.0, 320.0)

    assert not torch.allclose(phi_before, phi_after)


def test_model_from_dinov2_encoder_matches_real_checkpoint_embed_dim():
    """Regression test: different DINOv2 checkpoints report different
    embed_dim (768 for ViT-B, 1024 for ViT-L, ...). Blindly using
    NodeEncoderConfig's default (768) breaks the very first Linear layer
    against a differently-sized checkpoint — from_dinov2_encoder must wire
    the encoder's actual embed_dim through, not assume a fixed default."""

    class _StubEncoder:
        embed_dim = 1024  # e.g. a real ViT-L/14 DINOv2 checkpoint

    model = OrdSpaRSceneGraphModel.from_dinov2_encoder(_StubEncoder())
    assert model.node_encoder.config.dino_dim == 1024
    assert model.node_encoder.dino_branch[0].in_features == 1024

    bundles = [
        ObjectFeatureBundle(
            object_id=f"obj_{i}",
            dino_feature=torch.randn(1024).numpy(),
            centroid=[float(i), 0.0, float(i)],
            extent=[0.5, 0.5, 0.5],
            bbox=[0.0, 0.0, 10.0, 10.0],
            mask_area=1000.0,
            depth_std=0.01,
            visibility_ratio=0.9,
            detection_confidence=0.9,
        )
        for i in range(3)
    ]
    out = model(bundles, image_width=320.0, image_height=320.0)
    assert out["ordinal"].shape == (3, 2)  # no shape-mismatch RuntimeError


def test_model_checkpoint_round_trip(tmp_path):
    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel(OrdSpaRModelConfig())
    ckpt_path = tmp_path / "ordspar_test.pth"
    model.save_checkpoint(ckpt_path, epoch=3)
    assert ckpt_path.exists()

    loaded = OrdSpaRSceneGraphModel.load_checkpoint(ckpt_path)
    bundles = _make_scene(3)
    model.eval()
    loaded.eval()
    with torch.no_grad():
        out_a = model(bundles, 320.0, 320.0)
        out_b = loaded(bundles, 320.0, 320.0)
    assert torch.allclose(out_a["ordinal"], out_b["ordinal"])
