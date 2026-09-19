"""Unit tests for ordspar.edge_encoder — Stage 3 of the OrdSpaR integration."""

from __future__ import annotations

import math

import torch

from ordspar.edge_encoder import (
    EDGE_FEATURE_DIM,
    EdgeEncoder,
    EdgeEncoderConfig,
    build_edge_encoder_inputs,
    build_self_edge_mask,
    compute_pairwise_geometry_features,
)
from ordspar.node_encoder import ObjectFeatureBundle


def _make_bundle(obj_id: str, centroid, extent, bbox) -> ObjectFeatureBundle:
    return ObjectFeatureBundle(
        object_id=obj_id,
        dino_feature=torch.zeros(768).numpy(),
        centroid=centroid,
        extent=extent,
        bbox=bbox,
        mask_area=1000.0,
        depth_std=0.01,
        visibility_ratio=1.0,
        detection_confidence=0.9,
    )


def test_self_edge_mask_excludes_diagonal():
    mask = build_self_edge_mask(4)
    assert mask.shape == (4, 4)
    assert not mask.diagonal().any()
    assert mask.sum() == 4 * 4 - 4


def test_pairwise_features_shape_and_self_pair_values():
    centroids = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 2.0], [-1.0, 1.0, 0.5]])
    extents = torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])
    bboxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0], [20.0, 20.0, 30.0, 30.0]])

    feats = compute_pairwise_geometry_features(centroids, extents, bboxes)
    assert feats.shape == (3, 3, EDGE_FEATURE_DIM)

    # self-pairs: zero delta, zero distance, IoU=1, sin=0/cos=1, size_ratio=1
    for i in range(3):
        dx, dy, dz, dist, iou, sin_theta, cos_theta, size_ratio = feats[i, i]
        assert dx == 0 and dy == 0 and dz == 0
        assert dist == 0
        assert math.isclose(iou.item(), 1.0, abs_tol=1e-5)
        assert math.isclose(sin_theta.item(), 0.0, abs_tol=1e-5)
        assert math.isclose(cos_theta.item(), 1.0, abs_tol=1e-5)
        assert math.isclose(size_ratio.item(), 1.0, abs_tol=1e-5)


def test_pairwise_features_asymmetry_and_relations():
    centroids = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    extents = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    bboxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0]])

    feats = compute_pairwise_geometry_features(centroids, extents, bboxes)
    dx_01 = feats[0, 1, 0]
    dx_10 = feats[1, 0, 0]
    assert torch.isclose(dx_01, -dx_10)  # delta flips sign when direction reverses
    assert torch.isclose(feats[0, 1, 3], feats[1, 0, 3])  # distance is symmetric
    assert torch.isclose(feats[0, 1, 4], feats[1, 0, 4])  # IoU is symmetric
    # reversing direction rotates theta by pi, flipping the sign of both sin and cos
    assert torch.isclose(feats[0, 1, 5], -feats[1, 0, 5], atol=1e-6)  # sin(theta)
    assert torch.isclose(feats[0, 1, 6], -feats[1, 0, 6], atol=1e-6)  # cos(theta)


def test_pairwise_features_sin_cos_unit_circle():
    """sin(theta)^2 + cos(theta)^2 == 1 for every non-self pair."""
    centroids = torch.tensor([[0.0, 0.0, 0.0], [3.0, 1.0, -2.0], [-1.5, 0.0, 4.0]])
    extents = torch.tensor([[1.0, 1.0, 1.0]] * 3)
    bboxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0], [20.0, 20.0, 30.0, 30.0]])
    feats = compute_pairwise_geometry_features(centroids, extents, bboxes)
    sin_theta, cos_theta = feats[..., 5], feats[..., 6]
    unit_circle = sin_theta ** 2 + cos_theta ** 2
    assert torch.allclose(unit_circle, torch.ones_like(unit_circle), atol=1e-5)


def test_build_edge_encoder_inputs_from_bundles():
    bundles = [
        _make_bundle("a", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 10.0, 10.0]),
        _make_bundle("b", [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [20.0, 20.0, 30.0, 30.0]),
        _make_bundle("c", [-1.0, 0.5, 2.0], [2.0, 1.0, 1.0], [40.0, 40.0, 60.0, 60.0]),
    ]
    raw_feats, mask = build_edge_encoder_inputs(bundles)
    assert raw_feats.shape == (3, 3, EDGE_FEATURE_DIM)
    assert mask.shape == (3, 3)
    assert not mask.diagonal().any()


def test_edge_encoder_forward_shape_and_grad():
    torch.manual_seed(0)
    encoder = EdgeEncoder(EdgeEncoderConfig())
    raw = torch.randn(5, 5, EDGE_FEATURE_DIM, requires_grad=True)
    out = encoder(raw)
    assert out.shape == (5, 5, 64)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert raw.grad is not None
    assert encoder.proj[0].weight.grad is not None


def test_edge_encoder_encode_bundles_convenience():
    encoder = EdgeEncoder(EdgeEncoderConfig())
    bundles = [
        _make_bundle("a", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 10.0, 10.0]),
        _make_bundle("b", [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [20.0, 20.0, 30.0, 30.0]),
    ]
    edge_emb, mask = encoder.encode_bundles(bundles)
    assert edge_emb.shape == (2, 2, 64)
    assert mask.shape == (2, 2)


def test_edge_encoder_rejects_non_square_input():
    encoder = EdgeEncoder(EdgeEncoderConfig())
    raw = torch.randn(4, 5, EDGE_FEATURE_DIM)
    try:
        encoder(raw)
        assert False, "expected ValueError on non-square edge tensor"
    except ValueError:
        pass


def test_edge_encoder_rejects_wrong_feature_dim():
    encoder = EdgeEncoder(EdgeEncoderConfig())
    raw = torch.randn(4, 4, EDGE_FEATURE_DIM + 1)
    try:
        encoder(raw)
        assert False, "expected ValueError on wrong raw feature dim"
    except ValueError:
        pass
