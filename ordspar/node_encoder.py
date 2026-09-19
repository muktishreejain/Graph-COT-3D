"""
OrdSpaR — Node Encoder
=======================
Projects per-object raw features (frozen DINOv2 embedding + geometry/mask
statistics produced by the existing perception stages) into a single
256-dimensional node embedding consumed by the Relation-Aware Graph
Transformer (see ``ordspar/graph_transformer.py``, added in a later stage).

This module never calls SAM2, VGGT, or DINOv2 itself — those remain frozen
and run exactly where they already run today (``models/sam2_amg.py``,
``models/vggt_adapter.py``, ``models/dinov2_encoder.py``). ``NodeEncoder``
only consumes their already-extracted outputs, via ``ObjectFeatureBundle``.

Raw feature sources (existing pipeline schema, not invented here):
    - DINO feature      -> ``Dinov2Encoder.encode_crop()`` (models/dinov2_encoder.py)
    - centroid, extent  -> ``Object3D.to_dict()`` (pipeline/stage04_mask_projection.py)
    - bounding box      -> ``Object3D.to_dict()["bbox"]``
    - mask area         -> SAM2 AMG mask metadata (``area`` / ``mask_area``)
    - depth statistics  -> ``Object3D.to_dict()["centroid"][2]`` (depth mean)
                           and ``Object3D.to_dict()["depth_std"]``
    - visibility ratio  -> ``Object3D.to_dict()["visibility_estimate"]``
    - detection confidence -> SAM2 mask metadata ``sam_score`` (falls back to
                           ``Object3D.to_dict()["geometry_reliability"]`` when
                           mask metadata isn't available, e.g. in unit tests)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

# Order is fixed and must match `normalize_geometry_features`:
# [centroid(3), extent(3), bbox(4), mask_area(1), depth_mean(1), depth_std(1),
#  visibility_ratio(1), detection_confidence(1)]
GEOM_FEATURE_DIM = 15


@dataclass
class ObjectFeatureBundle:
    """Raw, un-normalized per-object features for one detected object.

    Holds exactly the inputs listed for the OrdSpaR node encoder, sourced
    from data already produced by the frozen perception stages. Construct
    directly for unit tests, or via `from_pipeline_outputs` when wiring up
    against real pipeline artifacts.
    """

    object_id: str
    dino_feature: np.ndarray  # shape (dino_dim,)
    centroid: Sequence[float]  # [x, y, z]
    extent: Sequence[float]  # [width, height, depth]
    bbox: Sequence[float]  # [x1, y1, x2, y2] in pixel coords
    mask_area: float  # pixel count
    depth_std: float
    visibility_ratio: float  # 0..1
    detection_confidence: float  # 0..1

    @property
    def depth_mean(self) -> float:
        """Mean scene depth for this object; VGGT centroid.z is the only
        per-object depth statistic currently produced upstream."""
        return float(self.centroid[2])

    @classmethod
    def from_pipeline_outputs(
        cls,
        object3d: Dict,
        dino_feature: np.ndarray,
        mask_meta: Optional[Dict] = None,
        detection_confidence: Optional[float] = None,
    ) -> "ObjectFeatureBundle":
        """Build a bundle from `Object3D.to_dict()` plus optional SAM2 mask
        metadata (the dicts already produced by stage04/stage01).

        Args:
            object3d: `Object3D.to_dict()` output (pipeline/stage04_mask_projection.py).
            dino_feature: frozen DINOv2 CLS embedding for this object's crop.
            mask_meta: SAM2 AMG mask record (``area``/``mask_area``, ``sam_score``).
                Optional so bundles can be built in tests without a mask.
            detection_confidence: overrides the SAM2 ``sam_score`` fallback.
        """
        mask_meta = mask_meta or {}
        mask_area = float(mask_meta.get("area", mask_meta.get("mask_area", 0)))
        if detection_confidence is None:
            detection_confidence = float(
                mask_meta.get("sam_score", object3d.get("geometry_reliability", 1.0))
            )
        return cls(
            object_id=str(object3d["id"]),
            dino_feature=np.asarray(dino_feature, dtype=np.float32),
            centroid=object3d["centroid"],
            extent=object3d["extent"],
            bbox=object3d["bbox"],
            mask_area=mask_area,
            depth_std=float(object3d.get("depth_std", 0.0)),
            visibility_ratio=float(object3d.get("visibility_estimate", 1.0)),
            detection_confidence=float(detection_confidence),
        )


def normalize_geometry_features(
    bundle: ObjectFeatureBundle,
    image_width: float,
    image_height: float,
) -> np.ndarray:
    """Assemble and normalize the 15-dim raw geometry vector for one object.

    Centroid/extent/depth stay in VGGT scene units (the point map is not
    metric — see `Object3D.to_dict()["scale_is_metric"]` — but is consistent
    within a single scene, which is what matters for relative comparisons).
    Only pixel-derived quantities (bbox, mask area) are normalized by image
    size to remove resolution dependence; ratios/confidences are already
    in [0, 1].
    """
    cx, cy, cz = (float(v) for v in bundle.centroid)
    ex, ey, ez = (float(v) for v in bundle.extent)
    x1, y1, x2, y2 = (float(v) for v in bundle.bbox)
    return np.array(
        [
            cx, cy, cz,
            ex, ey, ez,
            x1 / image_width, y1 / image_height, x2 / image_width, y2 / image_height,
            bundle.mask_area / (image_width * image_height),
            bundle.depth_mean,
            bundle.depth_std,
            bundle.visibility_ratio,
            bundle.detection_confidence,
        ],
        dtype=np.float32,
    )


def build_node_encoder_inputs(
    bundles: Sequence[ObjectFeatureBundle],
    image_width: float,
    image_height: float,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stack a list of per-object bundles into the two tensors `NodeEncoder.forward` expects.

    Returns:
        dino_features: (N, dino_dim) float32
        geom_features: (N, GEOM_FEATURE_DIM) float32
    """
    if not bundles:
        raise ValueError("build_node_encoder_inputs requires at least one object bundle")
    dino_dim = bundles[0].dino_feature.shape[-1]
    dino_arr = np.stack([b.dino_feature for b in bundles], axis=0)
    if dino_arr.shape[1] != dino_dim:
        raise ValueError("All object bundles must share the same DINO feature dimension")
    geom_arr = np.stack(
        [normalize_geometry_features(b, image_width, image_height) for b in bundles],
        axis=0,
    )
    dino_t = torch.from_numpy(dino_arr).to(device=device, dtype=torch.float32)
    geom_t = torch.from_numpy(geom_arr).to(device=device, dtype=torch.float32)
    return dino_t, geom_t


@dataclass
class NodeEncoderConfig:
    """Hyperparameters for `NodeEncoder`. `geom_dim` must match the length of
    the vector produced by `normalize_geometry_features` (GEOM_FEATURE_DIM)
    unless the caller supplies a custom geometry feature builder.

    `dino_hidden_dim + geom_hidden_dim` must equal `output_dim`: the two
    branches are concatenated directly (semantic features intentionally
    dominate geometry, 192 vs. 64) rather than passed through an extra
    fusion projection.
    """

    dino_dim: int = 768
    geom_dim: int = GEOM_FEATURE_DIM
    dino_hidden_dim: int = 192
    geom_hidden_dim: int = 64
    output_dim: int = 256
    max_objects: int = 12
    pos_embedding_dim: int = 16
    dropout: float = 0.1


class NodeEncoder(nn.Module):
    """Projects (DINO embedding, geometry/mask features) pairs into a shared
    256-dim node embedding space for the Relation-Aware Graph Transformer.

    Two independent branches (semantic vs. geometric) are projected and
    concatenated — 192 (DINO) + 64 (geometry) = 256 — so semantic content
    dominates the embedding. A learnable per-slot positional embedding is
    then added (projected up to `output_dim` and summed, not concatenated,
    since the concat already fills the target width) to distinguish object
    instances that would otherwise look identical to the graph transformer
    (e.g. two same-color/shape/material/size objects), before a final
    LayerNorm.
    """

    def __init__(self, config: Optional[NodeEncoderConfig] = None):
        super().__init__()
        self.config = config or NodeEncoderConfig()
        cfg = self.config
        if cfg.dino_hidden_dim + cfg.geom_hidden_dim != cfg.output_dim:
            raise ValueError(
                "dino_hidden_dim + geom_hidden_dim must equal output_dim "
                f"(got {cfg.dino_hidden_dim} + {cfg.geom_hidden_dim} != {cfg.output_dim})"
            )

        self.dino_branch = nn.Sequential(
            nn.Linear(cfg.dino_dim, cfg.dino_hidden_dim),
            nn.LayerNorm(cfg.dino_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.geom_branch = nn.Sequential(
            nn.Linear(cfg.geom_dim, cfg.geom_hidden_dim),
            nn.LayerNorm(cfg.geom_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        # Learnable per-slot positional embedding — breaks symmetry between
        # otherwise-identical object instances before graph reasoning.
        self.object_pos_embedding = nn.Embedding(cfg.max_objects, cfg.pos_embedding_dim)
        self.pos_proj = nn.Linear(cfg.pos_embedding_dim, cfg.output_dim)

        self.output_norm = nn.LayerNorm(cfg.output_dim)
        self.output_dropout = nn.Dropout(cfg.dropout)

    def forward(
        self,
        dino_features: torch.Tensor,
        geom_features: torch.Tensor,
        object_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            dino_features: (N, dino_dim) frozen DINOv2 embeddings.
            geom_features: (N, geom_dim) normalized geometry/mask features,
                as produced by `build_node_encoder_inputs`.
            object_indices: (N,) long tensor of positional slot indices in
                `[0, max_objects)`, one per object. Defaults to `arange(N)`
                (i.e. slot = position in the input list) when omitted.

        Returns:
            (N, output_dim) node embeddings.
        """
        if dino_features.ndim != 2 or geom_features.ndim != 2:
            raise ValueError("NodeEncoder expects batched inputs of shape (N, dim)")
        if dino_features.shape[0] != geom_features.shape[0]:
            raise ValueError("dino_features and geom_features must have the same N")

        num_objects = dino_features.shape[0]
        if object_indices is None:
            object_indices = torch.arange(num_objects, device=dino_features.device)
        if object_indices.numel() > 0 and int(object_indices.max().item()) >= self.config.max_objects:
            raise ValueError(
                f"object_indices must be < max_objects ({self.config.max_objects}); "
                f"got max index {int(object_indices.max().item())}. "
                "Increase NodeEncoderConfig.max_objects for scenes with more objects."
            )

        dino_emb = self.dino_branch(dino_features)
        geom_emb = self.geom_branch(geom_features)
        fused = torch.cat([dino_emb, geom_emb], dim=-1)

        pos_emb = self.object_pos_embedding(object_indices)
        fused = fused + self.pos_proj(pos_emb)

        return self.output_dropout(self.output_norm(fused))

    def encode_bundles(
        self,
        bundles: Sequence[ObjectFeatureBundle],
        image_width: float,
        image_height: float,
        object_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Convenience wrapper: bundles -> node embeddings in one call.
        `object_indices` defaults to the bundles' list order (slot i = bundles[i])."""
        device = next(self.parameters()).device
        dino_t, geom_t = build_node_encoder_inputs(bundles, image_width, image_height, device=device)
        return self(dino_t, geom_t, object_indices=object_indices)
