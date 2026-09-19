"""Unit tests for ordspar.losses — Stage 8 of the OrdSpaR integration."""

from __future__ import annotations

import torch

from ordspar.losses import (
    OrdSpaRLossConfig,
    attribute_loss,
    compute_total_loss,
    occlusion_bce_loss,
    ordinal_margin_loss,
    ordinal_ranking_loss,
    visibility_loss,
)


def test_attribute_loss_zero_for_perfect_one_hot_prediction():
    n = 3
    gt = {"shape": torch.tensor([0, 1, 2]), "color": torch.tensor([0, 0, 1])}
    logits = {
        "shape": torch.full((n, 3), -10.0).scatter_(1, gt["shape"].unsqueeze(1), 10.0),
        "color": torch.full((n, 2), -10.0).scatter_(1, gt["color"].unsqueeze(1), 10.0),
    }
    loss = attribute_loss(logits, gt)
    assert loss.item() < 1e-3


def test_attribute_loss_high_for_wrong_prediction():
    gt = {"shape": torch.tensor([0])}
    wrong_logits = {"shape": torch.tensor([[-10.0, 10.0, -10.0]])}
    loss = attribute_loss(wrong_logits, gt)
    assert loss.item() > 5.0


def test_ordinal_ranking_loss_zero_when_order_already_correct():
    # gt_lat strictly increasing 0<1<2; phi_lat matches order with a wide margin
    phi = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    gt_lat = torch.tensor([0.0, 1.0, 2.0])
    gt_depth = torch.tensor([0.0, 0.0, 0.0])  # all tied -> no depth signal
    loss = ordinal_ranking_loss(phi, gt_lat, gt_depth, margin=0.0)
    assert loss.item() < 1e-6


def test_ordinal_ranking_loss_positive_when_order_wrong():
    phi = torch.tensor([[2.0, 0.0], [1.0, 0.0], [0.0, 0.0]])  # reversed vs gt
    gt_lat = torch.tensor([0.0, 1.0, 2.0])
    gt_depth = torch.tensor([0.0, 0.0, 0.0])
    loss = ordinal_ranking_loss(phi, gt_lat, gt_depth, margin=0.0)
    assert loss.item() > 0.5


def test_ordinal_margin_loss_requires_larger_gap_than_ranking_loss():
    # correctly ordered but barely separated -> ranking loss ~0, margin loss > 0
    phi = torch.tensor([[0.0, 0.0], [0.01, 0.0]])
    gt_lat = torch.tensor([0.0, 1.0])
    gt_depth = torch.tensor([0.0, 0.0])
    rank_loss = ordinal_ranking_loss(phi, gt_lat, gt_depth, margin=0.0)
    margin_loss = ordinal_margin_loss(phi, gt_lat, gt_depth, margin=0.5)
    assert rank_loss.item() < 1e-6
    assert margin_loss.item() > 0.0


def test_ordinal_ranking_loss_ties_contribute_nothing():
    phi = torch.tensor([[5.0, 0.0], [-5.0, 0.0]])  # order doesn't matter, gt is tied
    gt_lat = torch.tensor([1.0, 1.0])
    gt_depth = torch.tensor([1.0, 1.0])
    loss = ordinal_ranking_loss(phi, gt_lat, gt_depth, margin=0.0)
    assert loss.item() == 0.0


def test_occlusion_bce_loss_masks_diagonal():
    probs = {
        "occludes": torch.tensor([[0.99, 0.9], [0.1, 0.99]]),  # diagonal garbage
        "occluded_by": torch.tensor([[0.99, 0.1], [0.9, 0.99]]),
    }
    gt_occludes = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    gt_occluded_by = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    valid_mask = torch.tensor([[False, True], [True, False]])
    loss = occlusion_bce_loss(probs, gt_occludes, gt_occluded_by, valid_mask)
    assert loss.item() < 0.2  # off-diagonal predictions are all correct despite garbage diagonal


def test_visibility_loss_zero_for_perfect_prediction():
    pred = torch.tensor([0.99, 0.01])
    gt = torch.tensor([1.0, 0.0])
    loss = visibility_loss(pred, gt)
    assert loss.item() < 0.02


def test_occlusion_and_visibility_loss_safe_under_autocast():
    """Regression test: F.binary_cross_entropy on post-sigmoid probabilities
    (both heads apply sigmoid internally) is explicitly disallowed under
    active autocast and raises RuntimeError unless forced to fp32 — this
    reproduces that exact scenario (CPU autocast enforces the same unsafe-op
    list as CUDA, so no GPU is needed to catch the regression)."""
    n = 4
    probs = {
        "occludes": torch.sigmoid(torch.randn(n, n)),
        "occluded_by": torch.sigmoid(torch.randn(n, n)),
    }
    gt_occludes = torch.zeros(n, n)
    gt_occluded_by = torch.zeros(n, n)
    valid_mask = ~torch.eye(n, dtype=torch.bool)
    visibility_scores = torch.sigmoid(torch.randn(n))
    gt_visibility = torch.rand(n)

    with torch.autocast(device_type="cpu", enabled=True):
        occ_loss = occlusion_bce_loss(probs, gt_occludes, gt_occluded_by, valid_mask)
        vis_loss = visibility_loss(visibility_scores, gt_visibility)

    assert torch.isfinite(occ_loss)
    assert torch.isfinite(vis_loss)


def test_compute_total_loss_combines_all_components_with_weights():
    n = 3
    predictions = {
        "attributes": {
            "shape": torch.randn(n, 3, requires_grad=True),
            "color": torch.randn(n, 8, requires_grad=True),
            "material": torch.randn(n, 2, requires_grad=True),
            "size": torch.randn(n, 2, requires_grad=True),
        },
        "ordinal": torch.randn(n, 2, requires_grad=True),
        "visibility": torch.sigmoid(torch.randn(n, requires_grad=True)),
        "occlusion": {
            "occludes": torch.sigmoid(torch.randn(n, n, requires_grad=True)),
            "occluded_by": torch.sigmoid(torch.randn(n, n, requires_grad=True)),
            "overlap": torch.sigmoid(torch.randn(n, n)),
        },
        "edge_mask": ~torch.eye(n, dtype=torch.bool),
    }
    gt_labels = {
        "shape": torch.tensor([0, 1, 2]),
        "color": torch.tensor([0, 1, 2]),
        "material": torch.tensor([0, 1, 0]),
        "size": torch.tensor([0, 1, 0]),
    }
    gt_lat = torch.tensor([0.0, 1.0, 2.0])
    gt_depth = torch.tensor([2.0, 1.0, 0.0])
    gt_occludes = torch.zeros(n, n)
    gt_occluded_by = torch.zeros(n, n)
    gt_visibility = torch.tensor([1.0, 0.5, 0.0])

    cfg = OrdSpaRLossConfig(attribute_weight=2.0, ranking_weight=1.0, margin_weight=0.5, occlusion_weight=1.0, visibility_weight=1.0)
    total, components = compute_total_loss(
        predictions, gt_labels, gt_lat, gt_depth, gt_occludes, gt_occluded_by, gt_visibility, cfg,
    )
    assert set(components.keys()) == {"attribute", "ranking", "margin", "occlusion", "visibility", "total"}
    expected_total = (
        cfg.attribute_weight * components["attribute"]
        + cfg.ranking_weight * components["ranking"]
        + cfg.margin_weight * components["margin"]
        + cfg.occlusion_weight * components["occlusion"]
        + cfg.visibility_weight * components["visibility"]
    )
    assert abs(components["total"] - expected_total) < 1e-4

    total.backward()
    assert predictions["ordinal"].grad is not None
    assert predictions["attributes"]["shape"].grad is not None
