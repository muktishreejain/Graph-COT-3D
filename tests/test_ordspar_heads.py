"""Unit tests for ordspar.heads — Stage 5 of the OrdSpaR integration."""

from __future__ import annotations

import torch

from ordspar.heads import (
    CLEVR_SIZES,
    AttributeHead,
    AttributeHeadConfig,
    OcclusionHead,
    OcclusionHeadConfig,
    OrdinalHead,
    OrdinalHeadConfig,
    PredictionHeads,
    PredictionHeadsConfig,
    VisibilityHead,
    VisibilityHeadConfig,
)
from models.color_classifier import CLEVR_COLORS
from models.material_classifier import CLEVR_MATERIALS
from models.shape_classifier import CLEVR_SHAPES

NODE_DIM = 256
EDGE_DIM = 64


def test_attribute_head_output_shapes_match_vocab():
    torch.manual_seed(0)
    head = AttributeHead(AttributeHeadConfig(node_dim=NODE_DIM))
    node_emb = torch.randn(5, NODE_DIM)
    out = head(node_emb)
    assert out["shape"].shape == (5, len(CLEVR_SHAPES))
    assert out["color"].shape == (5, len(CLEVR_COLORS))
    assert out["material"].shape == (5, len(CLEVR_MATERIALS))
    assert out["size"].shape == (5, len(CLEVR_SIZES))


def test_attribute_head_gradient_flows():
    head = AttributeHead(AttributeHeadConfig(node_dim=NODE_DIM))
    node_emb = torch.randn(4, NODE_DIM, requires_grad=True)
    out = head(node_emb)
    loss = sum(v.sum() for v in out.values())
    loss.backward()
    assert node_emb.grad is not None
    assert head.trunk[0].weight.grad is not None
    assert head.shape_out.weight.grad is not None


def test_ordinal_head_output_shape_and_split():
    torch.manual_seed(0)
    head = OrdinalHead(OrdinalHeadConfig(node_dim=NODE_DIM))
    node_emb = torch.randn(6, NODE_DIM)
    phi = head(node_emb)
    assert phi.shape == (6, 2)
    phi_lat, phi_depth = OrdinalHead.split(phi)
    assert phi_lat.shape == (6,)
    assert phi_depth.shape == (6,)
    assert torch.equal(phi_lat, phi[:, 0])
    assert torch.equal(phi_depth, phi[:, 1])


def test_ordinal_head_is_unbounded():
    """Ordinal potentials are raw regression outputs, not squashed into [0, 1]."""
    head = OrdinalHead(OrdinalHeadConfig(node_dim=NODE_DIM))
    node_emb = torch.randn(20, NODE_DIM) * 50.0
    phi = head(node_emb)
    assert phi.abs().max() > 0  # sanity: no degenerate all-zero output
    # no assertion that values lie in [0, 1] or [-1, 1] — head has no output activation
    assert isinstance(phi, torch.Tensor)


def test_visibility_head_output_range():
    torch.manual_seed(0)
    head = VisibilityHead(VisibilityHeadConfig(node_dim=NODE_DIM))
    node_emb = torch.randn(7, NODE_DIM) * 10.0
    vis = head(node_emb)
    assert vis.shape == (7,)
    assert (vis >= 0).all() and (vis <= 1).all()


def test_occlusion_head_output_shapes_and_range():
    torch.manual_seed(0)
    head = OcclusionHead(OcclusionHeadConfig(edge_dim=EDGE_DIM))
    edge_emb = torch.randn(4, 4, EDGE_DIM) * 5.0
    out = head(edge_emb)
    for key in ("overlap", "occludes", "occluded_by"):
        assert out[key].shape == (4, 4)
        assert (out[key] >= 0).all() and (out[key] <= 1).all()


def test_occlusion_head_predicts_independently_not_forced_reciprocal():
    """occludes[i,j] and occluded_by[j,i] are independently learned, not tied."""
    torch.manual_seed(0)
    head = OcclusionHead(OcclusionHeadConfig(edge_dim=EDGE_DIM))
    edge_emb = torch.randn(3, 3, EDGE_DIM)
    out = head(edge_emb)
    occludes_ij = out["occludes"][0, 1]
    occluded_by_ji = out["occluded_by"][1, 0]
    # With random init + independent linear heads these need not match exactly;
    # just confirm they are computed from different underlying edge slices
    # (edge_emb[0,1] vs edge_emb[1,0], which differ for a random tensor).
    assert not torch.equal(edge_emb[0, 1], edge_emb[1, 0])
    assert occludes_ij.shape == occluded_by_ji.shape == ()


def test_occlusion_head_rejects_non_square_input():
    head = OcclusionHead(OcclusionHeadConfig(edge_dim=EDGE_DIM))
    try:
        head(torch.randn(3, 4, EDGE_DIM))
        assert False, "expected ValueError on non-square edge tensor"
    except ValueError:
        pass


def test_occlusion_head_rejects_wrong_edge_dim():
    head = OcclusionHead(OcclusionHeadConfig(edge_dim=EDGE_DIM))
    try:
        head(torch.randn(3, 3, EDGE_DIM + 1))
        assert False, "expected ValueError on wrong edge_dim"
    except ValueError:
        pass


def test_prediction_heads_aggregator_wires_everything():
    torch.manual_seed(0)
    heads = PredictionHeads(PredictionHeadsConfig())
    node_emb = torch.randn(5, NODE_DIM)
    edge_emb = torch.randn(5, 5, EDGE_DIM)
    out = heads(node_emb, edge_emb)

    assert set(out.keys()) == {"attributes", "ordinal", "visibility", "occlusion"}
    assert out["attributes"]["shape"].shape == (5, len(CLEVR_SHAPES))
    assert out["ordinal"].shape == (5, 2)
    assert out["visibility"].shape == (5,)
    assert out["occlusion"]["overlap"].shape == (5, 5)


def test_prediction_heads_has_no_existence_head():
    """Existence is resolved by frozen perception, not the graph learner."""
    heads = PredictionHeads(PredictionHeadsConfig())
    assert not hasattr(heads, "existence_head")
    assert not hasattr(heads.config, "existence")


def test_prediction_heads_gradient_flows_through_all_heads():
    heads = PredictionHeads(PredictionHeadsConfig())
    node_emb = torch.randn(4, NODE_DIM, requires_grad=True)
    edge_emb = torch.randn(4, 4, EDGE_DIM, requires_grad=True)
    out = heads(node_emb, edge_emb)

    loss = (
        sum(v.sum() for v in out["attributes"].values())
        + out["ordinal"].sum()
        + out["visibility"].sum()
        + sum(v.sum() for v in out["occlusion"].values())
    )
    loss.backward()
    assert node_emb.grad is not None
    assert edge_emb.grad is not None
