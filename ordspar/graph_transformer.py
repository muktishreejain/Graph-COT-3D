"""
OrdSpaR — Relation-Aware Graph Transformer
============================================
The core trainable module: 4 stacked layers that jointly refine per-object
node embeddings and per-pair edge embeddings over the complete scene graph
built in Stage 3 (`ordspar/edge_encoder.py`).

Each layer:
  1. Node update — multi-head self-attention over nodes, where the raw
     QK attention logits get an additive per-head bias derived from the
     current edge embedding (`edge-biased attention`: geometry directly
     shapes which objects attend to which). Self-attention is masked out
     (an object has no spatial relation to itself — same convention as
     `edge_encoder.build_self_edge_mask`); identity information instead
     flows through the residual connection, not through attention.
  2. Node feed-forward network, residual + LayerNorm.
  3. Edge update — an MLP over [node_i, node_j, edge_ij] using the
     *freshly updated* node embeddings, residual + LayerNorm. This lets
     edge embeddings accumulate global scene context across layers, which
     is what later lets the Ordinal Head predict context-dependent
     `phi_lat`/`phi_depth` rather than a function of raw per-node geometry
     alone.

Operates on one scene (unbatched: node_emb (N, node_dim), edge_emb
(N, N, edge_dim)) at a time, matching `NodeEncoder`/`EdgeEncoder`. Batching
multiple scenes is a training-loop concern (padding + block-diagonal
masking), deferred to `train_ordspar.py`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class MultiHeadEdgeBiasedAttention(nn.Module):
    """Multi-head self-attention over nodes with an additive geometric bias
    from edge embeddings, and self-attention masked out entirely."""

    def __init__(self, node_dim: int, edge_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if node_dim % num_heads != 0:
            raise ValueError(f"node_dim ({node_dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = node_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(node_dim, node_dim)
        self.k_proj = nn.Linear(node_dim, node_dim)
        self.v_proj = nn.Linear(node_dim, node_dim)
        self.edge_bias_proj = nn.Linear(edge_dim, num_heads)
        self.out_proj = nn.Linear(node_dim, node_dim)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        node_emb: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_emb: (N, node_dim)
            edge_emb: (N, N, edge_dim) — edge_emb[i, j] describes edge i -> j.
            edge_mask: (N, N) bool, True = valid (query i may attend to key j).

        Returns:
            out: (N, node_dim) attended node features (pre-residual).
            attn: (N, N, num_heads) attention weights, 0 on masked entries.
        """
        n = node_emb.shape[0]
        q = self.q_proj(node_emb).view(n, self.num_heads, self.head_dim)
        k = self.k_proj(node_emb).view(n, self.num_heads, self.head_dim)
        v = self.v_proj(node_emb).view(n, self.num_heads, self.head_dim)

        # logits[i, j, h] = <q_i,h, k_j,h> * scale  (query i, key j)
        logits = torch.einsum("ihd,jhd->ijh", q, k) * self.scale
        logits = logits + self.edge_bias_proj(edge_emb)  # geometric bias, (N, N, H)

        logits = logits.masked_fill(~edge_mask.unsqueeze(-1), float("-inf"))
        attn = torch.softmax(logits, dim=1)  # softmax over keys j, for each query i
        # A query whose entire row is masked (e.g. a lone object in a 1-object
        # scene) yields softmax(all -inf) = NaN; such a node has no relational
        # partner, so its attention contribution is defined to be exactly 0 —
        # identity still flows through the residual connection.
        attn = torch.nan_to_num(attn, nan=0.0)
        attn = self.attn_dropout(attn)

        out = torch.einsum("ijh,jhd->ihd", attn, v).reshape(n, self.num_heads * self.head_dim)
        return self.out_proj(out), attn


class GraphTransformerLayer(nn.Module):
    """One Relation-Aware Graph Transformer layer: node update (edge-biased
    attention + FFN) followed by an edge update conditioned on the refined
    node embeddings."""

    def __init__(
        self,
        node_dim: int = 256,
        edge_dim: int = 64,
        num_heads: int = 8,
        ffn_dim: int = 1024,
        edge_hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = MultiHeadEdgeBiasedAttention(node_dim, edge_dim, num_heads, dropout)
        self.node_norm1 = nn.LayerNorm(node_dim)
        self.node_norm2 = nn.LayerNorm(node_dim)
        self.node_dropout = nn.Dropout(dropout)
        self.node_ffn = nn.Sequential(
            nn.Linear(node_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, node_dim),
            nn.Dropout(dropout),
        )

        self.edge_norm = nn.LayerNorm(edge_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, edge_hidden_dim),
            nn.LayerNorm(edge_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(edge_hidden_dim, edge_dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        node_emb: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (node_emb, edge_emb, attn_weights)."""
        attn_out, attn_weights = self.attn(node_emb, edge_emb, edge_mask)
        node_emb = self.node_norm1(node_emb + self.node_dropout(attn_out))
        node_emb = self.node_norm2(node_emb + self.node_ffn(node_emb))

        n = node_emb.shape[0]
        src = node_emb.unsqueeze(1).expand(n, n, -1)  # src[i, j] = node_emb[i]
        tgt = node_emb.unsqueeze(0).expand(n, n, -1)  # tgt[i, j] = node_emb[j]
        edge_input = torch.cat([src, tgt, edge_emb], dim=-1)
        edge_emb = self.edge_norm(edge_emb + self.edge_mlp(edge_input))

        return node_emb, edge_emb, attn_weights


@dataclass
class GraphTransformerConfig:
    node_dim: int = 256
    edge_dim: int = 64
    num_heads: int = 8
    num_layers: int = 4
    ffn_dim: int = 1024
    edge_hidden_dim: int = 128
    dropout: float = 0.1


class RelationAwareGraphTransformer(nn.Module):
    """Stacks `num_layers` `GraphTransformerLayer`s. Node embeddings entering
    this module come from `NodeEncoder`; edge embeddings from `EdgeEncoder`.
    Output node embeddings are what the Ordinal Head (Stage 5) consumes to
    predict context-dependent `phi_lat`/`phi_depth`."""

    def __init__(self, config: Optional[GraphTransformerConfig] = None):
        super().__init__()
        self.config = config or GraphTransformerConfig()
        cfg = self.config
        self.layers = nn.ModuleList(
            [
                GraphTransformerLayer(
                    node_dim=cfg.node_dim,
                    edge_dim=cfg.edge_dim,
                    num_heads=cfg.num_heads,
                    ffn_dim=cfg.ffn_dim,
                    edge_hidden_dim=cfg.edge_hidden_dim,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers)
            ]
        )

    def forward(
        self,
        node_emb: torch.Tensor,
        edge_emb: torch.Tensor,
        edge_mask: torch.Tensor,
        return_attention: bool = False,
    ):
        """
        Args:
            node_emb: (N, node_dim) from `NodeEncoder`.
            edge_emb: (N, N, edge_dim) from `EdgeEncoder`.
            edge_mask: (N, N) bool, False on the diagonal (see `build_self_edge_mask`).
            return_attention: if True, also return the per-layer attention weights
                (list of (N, N, num_heads) tensors) for inspection/visualization.

        Returns:
            (node_emb, edge_emb) refined embeddings, or
            (node_emb, edge_emb, attn_weights_per_layer) if `return_attention`.
        """
        cfg = self.config
        if node_emb.ndim != 2 or node_emb.shape[-1] != cfg.node_dim:
            raise ValueError(f"node_emb must have shape (N, {cfg.node_dim})")
        n = node_emb.shape[0]
        if edge_emb.shape != (n, n, cfg.edge_dim):
            raise ValueError(f"edge_emb must have shape ({n}, {n}, {cfg.edge_dim}), got {tuple(edge_emb.shape)}")
        if edge_mask.shape != (n, n):
            raise ValueError(f"edge_mask must have shape ({n}, {n}), got {tuple(edge_mask.shape)}")

        attn_weights_per_layer: Optional[List[torch.Tensor]] = [] if return_attention else None
        for layer in self.layers:
            node_emb, edge_emb, attn_weights = layer(node_emb, edge_emb, edge_mask)
            if return_attention:
                attn_weights_per_layer.append(attn_weights)

        if return_attention:
            return node_emb, edge_emb, attn_weights_per_layer
        return node_emb, edge_emb
