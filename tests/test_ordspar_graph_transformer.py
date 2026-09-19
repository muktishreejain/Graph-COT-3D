"""Unit tests for ordspar.graph_transformer — Stage 4 of the OrdSpaR integration."""

from __future__ import annotations

import torch

from ordspar.edge_encoder import build_self_edge_mask
from ordspar.graph_transformer import (
    GraphTransformerConfig,
    GraphTransformerLayer,
    MultiHeadEdgeBiasedAttention,
    RelationAwareGraphTransformer,
)

NODE_DIM = 256
EDGE_DIM = 64
NUM_HEADS = 8


def _random_scene(n: int, node_dim: int = NODE_DIM, edge_dim: int = EDGE_DIM, requires_grad: bool = False):
    node_emb = torch.randn(n, node_dim, requires_grad=requires_grad)
    edge_emb = torch.randn(n, n, edge_dim, requires_grad=requires_grad)
    edge_mask = build_self_edge_mask(n)
    return node_emb, edge_emb, edge_mask


def test_attention_rejects_indivisible_heads():
    try:
        MultiHeadEdgeBiasedAttention(node_dim=250, edge_dim=EDGE_DIM, num_heads=8)
        assert False, "expected ValueError when node_dim is not divisible by num_heads"
    except ValueError:
        pass


def test_attention_self_weight_is_zero():
    torch.manual_seed(0)
    attn_module = MultiHeadEdgeBiasedAttention(NODE_DIM, EDGE_DIM, NUM_HEADS, dropout=0.0)
    node_emb, edge_emb, edge_mask = _random_scene(6)
    _, attn = attn_module(node_emb, edge_emb, edge_mask)
    assert attn.shape == (6, 6, NUM_HEADS)
    diag = torch.diagonal(attn, dim1=0, dim2=1)  # (num_heads, 6)
    assert torch.allclose(diag, torch.zeros_like(diag))


def test_attention_rows_sum_to_one_off_diagonal():
    torch.manual_seed(0)
    attn_module = MultiHeadEdgeBiasedAttention(NODE_DIM, EDGE_DIM, NUM_HEADS, dropout=0.0)
    node_emb, edge_emb, edge_mask = _random_scene(5)
    _, attn = attn_module(node_emb, edge_emb, edge_mask)
    row_sums = attn.sum(dim=1)  # sum over keys j, for each query i, per head
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)


def test_attention_single_object_scene_no_nan():
    torch.manual_seed(0)
    attn_module = MultiHeadEdgeBiasedAttention(NODE_DIM, EDGE_DIM, NUM_HEADS, dropout=0.0)
    node_emb, edge_emb, edge_mask = _random_scene(1)
    out, attn = attn_module(node_emb, edge_emb, edge_mask)
    assert torch.isfinite(out).all()
    assert torch.isfinite(attn).all()
    assert torch.allclose(attn, torch.zeros_like(attn))


def test_edge_bias_changes_attention():
    """Attention weights must actually depend on the edge embeddings (the
    'edge-biased' part of edge-biased attention)."""
    torch.manual_seed(0)
    attn_module = MultiHeadEdgeBiasedAttention(NODE_DIM, EDGE_DIM, NUM_HEADS, dropout=0.0)
    node_emb, edge_emb_a, edge_mask = _random_scene(6)
    edge_emb_b = edge_emb_a + torch.randn_like(edge_emb_a) * 5.0
    _, attn_a = attn_module(node_emb, edge_emb_a, edge_mask)
    _, attn_b = attn_module(node_emb, edge_emb_b, edge_mask)
    assert not torch.allclose(attn_a, attn_b)


def test_graph_transformer_layer_output_shapes():
    torch.manual_seed(0)
    layer = GraphTransformerLayer(node_dim=NODE_DIM, edge_dim=EDGE_DIM, num_heads=NUM_HEADS)
    node_emb, edge_emb, edge_mask = _random_scene(7)
    out_node, out_edge, attn = layer(node_emb, edge_emb, edge_mask)
    assert out_node.shape == (7, NODE_DIM)
    assert out_edge.shape == (7, 7, EDGE_DIM)
    assert attn.shape == (7, 7, NUM_HEADS)
    assert torch.isfinite(out_node).all()
    assert torch.isfinite(out_edge).all()


def test_relation_aware_graph_transformer_default_config_matches_spec():
    model = RelationAwareGraphTransformer()
    assert model.config.num_layers == 4
    assert model.config.num_heads == 8
    assert model.config.node_dim == 256
    assert model.config.edge_dim == 64
    assert len(model.layers) == 4


def test_relation_aware_graph_transformer_forward_shapes():
    torch.manual_seed(0)
    model = RelationAwareGraphTransformer()
    node_emb, edge_emb, edge_mask = _random_scene(8)
    out_node, out_edge = model(node_emb, edge_emb, edge_mask)
    assert out_node.shape == (8, NODE_DIM)
    assert out_edge.shape == (8, 8, EDGE_DIM)
    assert torch.isfinite(out_node).all()
    assert torch.isfinite(out_edge).all()


def test_relation_aware_graph_transformer_return_attention():
    model = RelationAwareGraphTransformer()
    node_emb, edge_emb, edge_mask = _random_scene(4)
    out_node, out_edge, attn_per_layer = model(node_emb, edge_emb, edge_mask, return_attention=True)
    assert len(attn_per_layer) == 4
    for attn in attn_per_layer:
        assert attn.shape == (4, 4, NUM_HEADS)


def test_relation_aware_graph_transformer_gradient_flows_through_all_layers():
    torch.manual_seed(0)
    model = RelationAwareGraphTransformer()
    node_emb, edge_emb, edge_mask = _random_scene(6, requires_grad=True)
    out_node, out_edge = model(node_emb, edge_emb, edge_mask)
    (out_node.sum() + out_edge.sum()).backward()

    assert node_emb.grad is not None
    assert edge_emb.grad is not None
    for i, layer in enumerate(model.layers):
        assert layer.attn.q_proj.weight.grad is not None, f"layer {i} q_proj has no grad"
        assert layer.edge_mlp[0].weight.grad is not None, f"layer {i} edge_mlp has no grad"


def test_relation_aware_graph_transformer_rejects_wrong_edge_shape():
    model = RelationAwareGraphTransformer()
    node_emb = torch.randn(5, NODE_DIM)
    edge_emb = torch.randn(4, 4, EDGE_DIM)  # wrong N
    edge_mask = build_self_edge_mask(5)
    try:
        model(node_emb, edge_emb, edge_mask)
        assert False, "expected ValueError on mismatched edge_emb shape"
    except ValueError:
        pass


def test_relation_aware_graph_transformer_custom_config():
    cfg = GraphTransformerConfig(node_dim=256, edge_dim=64, num_heads=4, num_layers=2, ffn_dim=512)
    model = RelationAwareGraphTransformer(cfg)
    assert len(model.layers) == 2
    node_emb, edge_emb, edge_mask = _random_scene(5)
    out_node, out_edge = model(node_emb, edge_emb, edge_mask)
    assert out_node.shape == (5, NODE_DIM)
