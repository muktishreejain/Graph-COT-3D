"""
OrdSpaR — Edge Encoder
=======================
Builds a complete (fully-connected) directed graph over the objects in a
scene and projects each ordered pair's raw geometric features into a
64-dimensional edge embedding for the Relation-Aware Graph Transformer.

No `torch_geometric` is used (confirmed absent from this repo's
dependencies during Stage 1) — edges are stored densely as an
``(N, N, d_e)`` tensor plus an ``(N, N)`` boolean validity mask, rather than
a PyG `edge_index`. This is a deliberate choice, not a placeholder: scene
object counts here are small (CLEVR scenes cap at ~10), so the dense N×N
representation is both simpler and cheaper than sparse indexing, and it
lets the Relation-Aware Graph Transformer (Stage 4) apply per-pair
geometric attention bias as a plain tensor add.

Self-edges (i -> i) are part of the dense tensor (for uniform shape) but
are always excluded via the validity mask — an object does not have a
spatial relation to itself.

Raw per-pair features (8-dim, ordered i -> j):
    [dx, dy, dz, euclidean_distance, bbox_iou, sin(theta), cos(theta), size_ratio]
where theta = atan2(dz, dx) is the lateral-depth bearing from i to j.
sin/cos of theta are used instead of the raw angle to avoid the ±pi
discontinuity while preserving directional information. Projected to a
64-dim embedding via a shared 2-layer MLP.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ordspar.node_encoder import ObjectFeatureBundle

# Order is fixed and must match `compute_pairwise_geometry_features`:
# [dx, dy, dz, distance, iou, sin(theta), cos(theta), size_ratio]
EDGE_FEATURE_DIM = 8

_SIZE_RATIO_EPS = 1e-6


def _bbox_iou_matrix(bboxes: torch.Tensor) -> torch.Tensor:
    """Pairwise 2D IoU between axis-aligned boxes.

    Args:
        bboxes: (N, 4) tensor of [x1, y1, x2, y2] in pixel coords.

    Returns:
        (N, N) IoU matrix; symmetric, 1.0 on the diagonal.
    """
    x1, y1, x2, y2 = bboxes.unbind(dim=-1)
    area = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)  # (N,)

    ix1 = torch.max(x1.unsqueeze(1), x1.unsqueeze(0))
    iy1 = torch.max(y1.unsqueeze(1), y1.unsqueeze(0))
    ix2 = torch.min(x2.unsqueeze(1), x2.unsqueeze(0))
    iy2 = torch.min(y2.unsqueeze(1), y2.unsqueeze(0))
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)  # (N, N)

    union = area.unsqueeze(1) + area.unsqueeze(0) - inter
    return inter / union.clamp(min=1e-6)


def compute_pairwise_geometry_features(
    centroids: torch.Tensor,
    extents: torch.Tensor,
    bboxes: torch.Tensor,
) -> torch.Tensor:
    """Compute the raw 7-dim edge feature for every ordered object pair.

    Args:
        centroids: (N, 3) VGGT scene-space centroids.
        extents: (N, 3) object [width, height, depth].
        bboxes: (N, 4) pixel-space [x1, y1, x2, y2].

    Returns:
        (N, N, EDGE_FEATURE_DIM) tensor; entry [i, j] describes the edge
        i -> j (e.g. dx = centroid_j.x - centroid_i.x). Self-pairs (i == i)
        are filled with well-defined values (zeros / distance 0 / IoU 1 /
        sin=0,cos=1 / size_ratio 1) but must be excluded via
        `build_self_edge_mask` before use, since an object has no relation
        to itself.
    """
    if centroids.ndim != 2 or centroids.shape[-1] != 3:
        raise ValueError("centroids must have shape (N, 3)")
    if extents.ndim != 2 or extents.shape[-1] != 3:
        raise ValueError("extents must have shape (N, 3)")
    if bboxes.ndim != 2 or bboxes.shape[-1] != 4:
        raise ValueError("bboxes must have shape (N, 4)")

    delta = centroids.unsqueeze(0) - centroids.unsqueeze(1)  # delta[i, j] = c_j - c_i (edge i -> j)
    dx, dy, dz = delta.unbind(dim=-1)
    distance = torch.linalg.norm(delta, dim=-1)

    # Lateral-depth bearing from i to j (x = lateral, z = depth), the plane
    # CLEVR's left_of/right_of/front_of/behind relations are defined over.
    # sin/cos (rather than the raw angle) avoid the +-pi wraparound
    # discontinuity while preserving full directional information.
    theta = torch.atan2(dz, dx)
    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)

    iou = _bbox_iou_matrix(bboxes)

    size = extents.prod(dim=-1).clamp(min=_SIZE_RATIO_EPS)  # crude volume proxy
    size_ratio = size.unsqueeze(0) / size.unsqueeze(1)  # size_ratio[i, j] = size_j / size_i

    return torch.stack([dx, dy, dz, distance, iou, sin_theta, cos_theta, size_ratio], dim=-1)


def build_self_edge_mask(num_objects: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """(N, N) bool mask, True = valid edge, False = self-edge (i == j) to mask out."""
    return ~torch.eye(num_objects, dtype=torch.bool, device=device)


def build_edge_encoder_inputs(
    bundles: Sequence[ObjectFeatureBundle],
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble the dense raw edge-feature tensor and validity mask from a
    list of per-object bundles (in `ordspar.node_encoder`), for a complete
    directed graph over all objects in one scene.

    Returns:
        raw_edge_features: (N, N, EDGE_FEATURE_DIM) float32
        valid_edge_mask: (N, N) bool, False on the diagonal
    """
    if not bundles:
        raise ValueError("build_edge_encoder_inputs requires at least one object bundle")
    centroids = torch.tensor([list(b.centroid) for b in bundles], dtype=torch.float32, device=device)
    extents = torch.tensor([list(b.extent) for b in bundles], dtype=torch.float32, device=device)
    bboxes = torch.tensor([list(b.bbox) for b in bundles], dtype=torch.float32, device=device)

    raw_edge_features = compute_pairwise_geometry_features(centroids, extents, bboxes)
    valid_edge_mask = build_self_edge_mask(len(bundles), device=device)
    return raw_edge_features, valid_edge_mask


@dataclass
class EdgeEncoderConfig:
    """Hyperparameters for `EdgeEncoder`."""

    raw_edge_dim: int = EDGE_FEATURE_DIM
    output_dim: int = 64
    dropout: float = 0.1


class EdgeEncoder(nn.Module):
    """Projects raw per-pair geometric features into a 64-dim edge embedding.

    Operates on the dense (N, N, raw_edge_dim) representation from
    `build_edge_encoder_inputs`: the same shared MLP is applied to every
    ordered pair (including masked self-pairs, which the caller — the
    Relation-Aware Graph Transformer's attention — must exclude using the
    validity mask when consuming these embeddings).
    """

    def __init__(self, config: Optional[EdgeEncoderConfig] = None):
        super().__init__()
        self.config = config or EdgeEncoderConfig()
        cfg = self.config

        self.proj = nn.Sequential(
            nn.Linear(cfg.raw_edge_dim, cfg.output_dim),
            nn.LayerNorm(cfg.output_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, raw_edge_features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            raw_edge_features: (N, N, raw_edge_dim), as produced by
                `compute_pairwise_geometry_features` / `build_edge_encoder_inputs`.

        Returns:
            (N, N, output_dim) edge embeddings.
        """
        if raw_edge_features.ndim != 3:
            raise ValueError("EdgeEncoder expects input of shape (N, N, raw_edge_dim)")
        n, n2, d = raw_edge_features.shape
        if n != n2:
            raise ValueError(f"raw_edge_features must be square in its first two dims, got ({n}, {n2})")
        if d != self.config.raw_edge_dim:
            raise ValueError(f"expected raw_edge_dim={self.config.raw_edge_dim}, got {d}")

        flat = raw_edge_features.reshape(n * n, d)
        projected = self.proj(flat)
        return projected.reshape(n, n, self.config.output_dim)

    def encode_bundles(self, bundles: Sequence[ObjectFeatureBundle]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience wrapper: bundles -> (edge embeddings, validity mask)."""
        device = next(self.parameters()).device
        raw_edge_features, valid_edge_mask = build_edge_encoder_inputs(bundles, device=device)
        return self(raw_edge_features), valid_edge_mask
