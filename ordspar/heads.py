"""
OrdSpaR — Prediction Heads
============================
Lightweight MLP decoders on top of the Relation-Aware Graph Transformer's
refined node/edge embeddings. The transformer (Stage 4) remains the
primary representational component; every head here is 2 Linear layers
(one hidden + one output) — no head does its own relational reasoning.

Node heads (operate on (N, node_dim) node embeddings):
    - AttributeHead   -> shape, color, material, size (classification logits)
    - OrdinalHead     -> phi_lat, phi_depth (continuous ordinal potentials)
    - VisibilityHead  -> visibility score in [0, 1]

Edge head (operates on (N, N, edge_dim) edge embeddings):
    - OcclusionHead   -> overlap, occludes, occluded_by (each in [0, 1])

No Existence Head: object existence is already resolved by the frozen
perception pipeline (SAM2 mask discovery); the graph learner only refines
scene graph semantics over objects perception has already committed to.

left_of/right_of/front_of/behind are deliberately NOT predicted here —
Stage 6's Symbolic Decoder derives them deterministically from
`phi_lat`/`phi_depth`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from models.color_classifier import CLEVR_COLORS
from models.material_classifier import CLEVR_MATERIALS
from models.shape_classifier import CLEVR_SHAPES

# No dedicated size-classifier module exists upstream (size is inferred
# heuristically in graph/scene_graph_builder.py::_infer_lateral_size); this
# mirrors that module's binary convention.
CLEVR_SIZES = ("small", "large")


# ── Attribute Head ──────────────────────────────────────────────────────────


@dataclass
class AttributeHeadConfig:
    node_dim: int = 256
    hidden_dim: int = 128
    dropout: float = 0.1
    num_shapes: int = len(CLEVR_SHAPES)
    num_colors: int = len(CLEVR_COLORS)
    num_materials: int = len(CLEVR_MATERIALS)
    num_sizes: int = len(CLEVR_SIZES)


class AttributeHead(nn.Module):
    """Shared hidden layer, four independent linear classifiers — one per
    attribute. Returns raw logits; softmax/argmax happens in the loss
    (Stage 8) and symbolic decoding (Stage 6/7) respectively."""

    def __init__(self, config: Optional[AttributeHeadConfig] = None):
        super().__init__()
        self.config = config or AttributeHeadConfig()
        cfg = self.config
        self.trunk = nn.Sequential(
            nn.Linear(cfg.node_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.shape_out = nn.Linear(cfg.hidden_dim, cfg.num_shapes)
        self.color_out = nn.Linear(cfg.hidden_dim, cfg.num_colors)
        self.material_out = nn.Linear(cfg.hidden_dim, cfg.num_materials)
        self.size_out = nn.Linear(cfg.hidden_dim, cfg.num_sizes)

    def forward(self, node_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """node_emb: (N, node_dim) -> dict of per-attribute logits, each (N, num_classes)."""
        h = self.trunk(node_emb)
        return {
            "shape": self.shape_out(h),
            "color": self.color_out(h),
            "material": self.material_out(h),
            "size": self.size_out(h),
        }


# ── Ordinal Head ─────────────────────────────────────────────────────────────


@dataclass
class OrdinalHeadConfig:
    node_dim: int = 256
    hidden_dim: int = 64
    dropout: float = 0.1


class OrdinalHead(nn.Module):
    """Predicts phi_lat and phi_depth from the transformer-refined node
    embedding — i.e. context-dependent, per the Stage-4 design decision.
    Unbounded regression output (no output activation): these are learned
    ordinal potentials, not probabilities, and only their relative order
    per axis matters (compared deterministically in Stage 6)."""

    def __init__(self, config: Optional[OrdinalHeadConfig] = None):
        super().__init__()
        self.config = config or OrdinalHeadConfig()
        cfg = self.config
        self.mlp = nn.Sequential(
            nn.Linear(cfg.node_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 2),
        )

    def forward(self, node_emb: torch.Tensor) -> torch.Tensor:
        """node_emb: (N, node_dim) -> (N, 2), columns [phi_lat, phi_depth]."""
        return self.mlp(node_emb)

    @staticmethod
    def split(phi: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(N, 2) -> (phi_lat (N,), phi_depth (N,))."""
        return phi[..., 0], phi[..., 1]


# ── Visibility Head ──────────────────────────────────────────────────────────


@dataclass
class VisibilityHeadConfig:
    node_dim: int = 256
    hidden_dim: int = 64
    dropout: float = 0.1


class VisibilityHead(nn.Module):
    """Predicts a per-object visibility score in [0, 1]."""

    def __init__(self, config: Optional[VisibilityHeadConfig] = None):
        super().__init__()
        self.config = config or VisibilityHeadConfig()
        cfg = self.config
        self.mlp = nn.Sequential(
            nn.Linear(cfg.node_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, node_emb: torch.Tensor) -> torch.Tensor:
        """node_emb: (N, node_dim) -> (N,) visibility score in [0, 1]."""
        return torch.sigmoid(self.mlp(node_emb).squeeze(-1))


# ── Occlusion Head (edge head) ────────────────────────────────────────────────


@dataclass
class OcclusionHeadConfig:
    edge_dim: int = 64
    hidden_dim: int = 32
    dropout: float = 0.1


class OcclusionHead(nn.Module):
    """Predicts overlap/occludes/occluded_by from pairwise edge embeddings.

    Operates on the dense (N, N, edge_dim) tensor; the caller is
    responsible for ignoring diagonal (self-pair) entries via the same
    validity mask used throughout `ordspar` (an object cannot occlude
    itself). `occludes[i, j]` = "does i occlude j"; note this is NOT
    constrained to equal `occluded_by[j, i]` — both are predicted
    independently so the model can express asymmetric/uncertain cases
    rather than being forced into hard reciprocity.
    """

    def __init__(self, config: Optional[OcclusionHeadConfig] = None):
        super().__init__()
        self.config = config or OcclusionHeadConfig()
        cfg = self.config
        self.mlp = nn.Sequential(
            nn.Linear(cfg.edge_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 3),
        )

    def forward(self, edge_emb: torch.Tensor) -> Dict[str, torch.Tensor]:
        """edge_emb: (N, N, edge_dim) -> dict of (N, N) probabilities:
        'overlap', 'occludes', 'occluded_by'."""
        if edge_emb.ndim != 3:
            raise ValueError("OcclusionHead expects input of shape (N, N, edge_dim)")
        n, n2, d = edge_emb.shape
        if n != n2:
            raise ValueError(f"edge_emb must be square in its first two dims, got ({n}, {n2})")
        if d != self.config.edge_dim:
            raise ValueError(f"expected edge_dim={self.config.edge_dim}, got {d}")

        probs = torch.sigmoid(self.mlp(edge_emb.reshape(n * n, d)).reshape(n, n, 3))
        return {
            "overlap": probs[..., 0],
            "occludes": probs[..., 1],
            "occluded_by": probs[..., 2],
        }


# ── Aggregator ────────────────────────────────────────────────────────────────


@dataclass
class PredictionHeadsConfig:
    attribute: AttributeHeadConfig = field(default_factory=AttributeHeadConfig)
    ordinal: OrdinalHeadConfig = field(default_factory=OrdinalHeadConfig)
    visibility: VisibilityHeadConfig = field(default_factory=VisibilityHeadConfig)
    occlusion: OcclusionHeadConfig = field(default_factory=OcclusionHeadConfig)


class PredictionHeads(nn.Module):
    """Bundles the four heads for convenient use in the training loop
    (Stage 8) and pipeline integration (Stage 7): one call from
    (node_emb, edge_emb) -> all raw predictions."""

    def __init__(self, config: Optional[PredictionHeadsConfig] = None):
        super().__init__()
        self.config = config or PredictionHeadsConfig()
        cfg = self.config
        self.attribute_head = AttributeHead(cfg.attribute)
        self.ordinal_head = OrdinalHead(cfg.ordinal)
        self.visibility_head = VisibilityHead(cfg.visibility)
        self.occlusion_head = OcclusionHead(cfg.occlusion)

    def forward(self, node_emb: torch.Tensor, edge_emb: torch.Tensor) -> Dict[str, object]:
        return {
            "attributes": self.attribute_head(node_emb),
            "ordinal": self.ordinal_head(node_emb),
            "visibility": self.visibility_head(node_emb),
            "occlusion": self.occlusion_head(edge_emb),
        }
