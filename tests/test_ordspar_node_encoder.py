"""Unit tests for ordspar.node_encoder — Stage 2 of the OrdSpaR integration."""

from __future__ import annotations

import numpy as np
import torch

from ordspar.node_encoder import (
    GEOM_FEATURE_DIM,
    NodeEncoder,
    NodeEncoderConfig,
    ObjectFeatureBundle,
    build_node_encoder_inputs,
    normalize_geometry_features,
)


def _make_object3d(obj_id: str = "obj_0") -> dict:
    return {
        "id": obj_id,
        "label": "large red rubber sphere",
        "centroid": [1.2, 0.5, -3.4],
        "extent": [0.8, 0.8, 0.8],
        "visibility_estimate": 0.87,
        "num_points": 512,
        "bbox": [100.0, 120.0, 220.0, 260.0],
        "fallback_used": False,
        "geometry_reliability": 0.95,
        "depth_std": 0.02,
        "scale_is_metric": False,
    }


def _make_bundle(obj_id: str = "obj_0", dino_dim: int = 768) -> ObjectFeatureBundle:
    dino_feature = np.random.randn(dino_dim).astype(np.float32)
    mask_meta = {"area": 3400, "sam_score": 0.93}
    return ObjectFeatureBundle.from_pipeline_outputs(
        _make_object3d(obj_id), dino_feature, mask_meta=mask_meta
    )


def test_bundle_from_pipeline_outputs_maps_fields():
    bundle = _make_bundle()
    assert bundle.object_id == "obj_0"
    assert bundle.centroid == [1.2, 0.5, -3.4]
    assert bundle.depth_mean == -3.4
    assert bundle.depth_std == 0.02
    assert bundle.visibility_ratio == 0.87
    assert bundle.mask_area == 3400.0
    assert bundle.detection_confidence == 0.93


def test_bundle_falls_back_without_mask_meta():
    dino_feature = np.zeros(768, dtype=np.float32)
    bundle = ObjectFeatureBundle.from_pipeline_outputs(_make_object3d(), dino_feature)
    assert bundle.mask_area == 0.0
    # falls back to geometry_reliability when no mask_meta is supplied
    assert bundle.detection_confidence == 0.95


def test_normalize_geometry_features_shape_and_range():
    bundle = _make_bundle()
    feats = normalize_geometry_features(bundle, image_width=320.0, image_height=320.0)
    assert feats.shape == (GEOM_FEATURE_DIM,)
    assert feats.dtype == np.float32
    # bbox coords normalized into [0, 1] given image size covers the bbox
    x1_norm, y1_norm, x2_norm, y2_norm = feats[6:10]
    assert 0.0 <= x1_norm <= 1.0
    assert 0.0 <= y1_norm <= 1.0
    assert 0.0 <= x2_norm <= 1.0
    assert 0.0 <= y2_norm <= 1.0


def test_build_node_encoder_inputs_stacks_batch():
    bundles = [_make_bundle(f"obj_{i}") for i in range(4)]
    dino_t, geom_t = build_node_encoder_inputs(bundles, image_width=320.0, image_height=320.0)
    assert dino_t.shape == (4, 768)
    assert geom_t.shape == (4, GEOM_FEATURE_DIM)


def test_build_node_encoder_inputs_rejects_empty():
    try:
        build_node_encoder_inputs([], image_width=320.0, image_height=320.0)
        assert False, "expected ValueError on empty bundle list"
    except ValueError:
        pass


def test_node_encoder_forward_shape_and_grad():
    torch.manual_seed(0)
    encoder = NodeEncoder(NodeEncoderConfig(dino_dim=768))
    bundles = [_make_bundle(f"obj_{i}") for i in range(5)]
    dino_t, geom_t = build_node_encoder_inputs(bundles, image_width=320.0, image_height=320.0)
    dino_t.requires_grad_(True)

    out = encoder(dino_t, geom_t)
    assert out.shape == (5, 256)
    assert torch.isfinite(out).all()

    out.sum().backward()
    assert dino_t.grad is not None
    assert encoder.dino_branch[0].weight.grad is not None
    assert encoder.geom_branch[0].weight.grad is not None


def test_node_encoder_encode_bundles_convenience():
    encoder = NodeEncoder(NodeEncoderConfig(dino_dim=768))
    bundles = [_make_bundle(f"obj_{i}") for i in range(3)]
    out = encoder.encode_bundles(bundles, image_width=320.0, image_height=320.0)
    assert out.shape == (3, 256)


def test_node_encoder_rejects_mismatched_batch_dims():
    encoder = NodeEncoder(NodeEncoderConfig(dino_dim=768))
    dino_t = torch.randn(4, 768)
    geom_t = torch.randn(3, GEOM_FEATURE_DIM)
    try:
        encoder(dino_t, geom_t)
        assert False, "expected ValueError on mismatched batch size"
    except ValueError:
        pass


def test_node_encoder_branch_dims_match_spec():
    encoder = NodeEncoder(NodeEncoderConfig(dino_dim=768))
    assert encoder.dino_branch[0].out_features == 192
    assert encoder.geom_branch[0].out_features == 64
    assert encoder.config.output_dim == 256


def test_node_encoder_config_rejects_mismatched_fusion_dims():
    try:
        NodeEncoder(NodeEncoderConfig(dino_hidden_dim=100, geom_hidden_dim=100, output_dim=256))
        assert False, "expected ValueError when branch dims don't sum to output_dim"
    except ValueError:
        pass


def test_node_encoder_positional_embedding_breaks_symmetry():
    """Two objects with identical raw features must get different embeddings
    when assigned different positional slots."""
    torch.manual_seed(0)
    encoder = NodeEncoder(NodeEncoderConfig(dino_dim=768))
    dino_t = torch.randn(1, 768).repeat(2, 1)
    geom_t = torch.randn(1, GEOM_FEATURE_DIM).repeat(2, 1)
    encoder.eval()  # disable dropout so the only source of difference is position
    out = encoder(dino_t, geom_t, object_indices=torch.tensor([0, 1]))
    assert not torch.allclose(out[0], out[1])


def test_node_encoder_rejects_object_index_beyond_max_objects():
    encoder = NodeEncoder(NodeEncoderConfig(dino_dim=768, max_objects=12))
    dino_t = torch.randn(1, 768)
    geom_t = torch.randn(1, GEOM_FEATURE_DIM)
    try:
        encoder(dino_t, geom_t, object_indices=torch.tensor([12]))
        assert False, "expected ValueError for object index >= max_objects"
    except ValueError:
        pass
