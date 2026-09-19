"""
OrdSpaR — Training Losses
=============================
Pure tensor-in/tensor-out loss functions for `train_ordspar.py`. Each loss
operates on one scene's OrdSpaR predictions (`ordspar/model.py`'s
`forward()` output) against GT tensors built by
`ordspar/dataset.py::encode_targets` from `clevr/gt_scene_graph.py`
output — no dataset/dict handling here, so every loss is testable with
synthetic tensors alone.

No Existence BCE: the Existence Head was intentionally removed (Stage 5) —
object existence is already resolved by the frozen perception pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


@dataclass
class OrdSpaRLossConfig:
    attribute_weight: float = 1.0
    ranking_weight: float = 1.0
    margin_weight: float = 1.0
    occlusion_weight: float = 1.0
    visibility_weight: float = 1.0
    ranking_margin: float = 0.0
    # Should exceed SymbolicDecoderConfig's lateral_margin/depth_margin
    # (Stage 6) so trained potentials clear the decoder's deadzone.
    separation_margin: float = 0.5


def attribute_loss(attribute_logits: Dict[str, torch.Tensor], gt_labels: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Sum of per-attribute cross-entropy (shape/color/material/size)."""
    total = None
    for attr_name, logits in attribute_logits.items():
        term = F.cross_entropy(logits, gt_labels[attr_name])
        total = term if total is None else total + term
    return total if total is not None else torch.zeros(())


def _pairwise_hinge_loss(values: torch.Tensor, gt_values: torch.Tensor, margin: float) -> torch.Tensor:
    """mean(relu(margin - sign(gt_j - gt_i) * (v_j - v_i))) over all ordered
    pairs with a nonzero GT difference. Tied-GT pairs contribute nothing —
    there is no ordinal signal to enforce between them."""
    n = values.shape[0]
    if n < 2:
        return values.new_zeros(())
    v_diff = values.unsqueeze(0) - values.unsqueeze(1)  # v_diff[i, j] = v_j - v_i
    gt_diff = gt_values.unsqueeze(0) - gt_values.unsqueeze(1)  # gt_diff[i, j] = gt_j - gt_i
    y = torch.sign(gt_diff)
    valid = y != 0
    if valid.sum() == 0:
        return values.new_zeros(())
    hinge = F.relu(margin - y * v_diff)
    return hinge[valid].mean()


def ordinal_ranking_loss(
    phi: torch.Tensor,
    gt_lat: torch.Tensor,
    gt_depth: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """Ordinal Ranking Loss: enforces phi_lat/phi_depth have the correct
    RELATIVE ORDER vs. GT centroid lateral(x)/depth(z), with a (typically
    zero) margin — order-correctness only, no minimum separation."""
    phi_lat, phi_depth = phi[:, 0], phi[:, 1]
    return 0.5 * (
        _pairwise_hinge_loss(phi_lat, gt_lat, margin)
        + _pairwise_hinge_loss(phi_depth, gt_depth, margin)
    )


def ordinal_margin_loss(
    phi: torch.Tensor,
    gt_lat: torch.Tensor,
    gt_depth: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Margin Loss: same mechanics as `ordinal_ranking_loss` but with a
    nonzero separation margin, pushing correctly-ordered pairs further
    apart so the Symbolic Decoder's margin deadzone (Stage 6) doesn't
    erase real relations at inference time."""
    return ordinal_ranking_loss(phi, gt_lat, gt_depth, margin=margin)


def occlusion_bce_loss(
    occlusion_probs: Dict[str, torch.Tensor],
    gt_occludes: torch.Tensor,
    gt_occluded_by: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """BCE for occludes/occluded_by over valid (off-diagonal) pairs only.

    'overlap' has no discrete GT relation label to supervise directly — it
    is trained indirectly via the OcclusionHead's shared trunk with
    occludes/occluded_by (see ordspar/heads.py::OcclusionHead).

    `OcclusionHead` already applies sigmoid internally (Stage 5), so this
    receives probabilities, not logits — plain `binary_cross_entropy` on
    probabilities is explicitly disallowed under autocast (numerically
    unsafe in fp16). Forcing fp32 for just this op (rather than switching
    to the logits-based variant, which would require changing the head's
    already-approved API) keeps train_ordspar.py's `--mixed_precision`
    working without touching ordspar/heads.py.
    """
    occludes_pred = occlusion_probs["occludes"][valid_mask]
    occluded_by_pred = occlusion_probs["occluded_by"][valid_mask]
    with torch.autocast(device_type=occludes_pred.device.type, enabled=False):
        occludes_loss = F.binary_cross_entropy(occludes_pred.float(), gt_occludes[valid_mask].float())
        occluded_by_loss = F.binary_cross_entropy(occluded_by_pred.float(), gt_occluded_by[valid_mask].float())
    return 0.5 * (occludes_loss + occluded_by_loss)


def visibility_loss(visibility_scores: torch.Tensor, gt_visibility: torch.Tensor) -> torch.Tensor:
    """BCE between predicted and GT (mask-measured) visibility scores, both
    already in [0, 1]. Forced to fp32 under a locally-disabled autocast —
    see `occlusion_bce_loss`'s docstring for why."""
    with torch.autocast(device_type=visibility_scores.device.type, enabled=False):
        return F.binary_cross_entropy(visibility_scores.float(), gt_visibility.float())


def compute_total_loss(
    predictions: Dict[str, object],
    gt_labels: Dict[str, torch.Tensor],
    gt_lat: torch.Tensor,
    gt_depth: torch.Tensor,
    gt_occludes: torch.Tensor,
    gt_occluded_by: torch.Tensor,
    gt_visibility: torch.Tensor,
    config: Optional[OrdSpaRLossConfig] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Combine all losses with configured weights.

    `predictions` is `OrdSpaRSceneGraphModel.forward()`'s output dict
    (`'attributes'`, `'ordinal'`, `'visibility'`, `'occlusion'`, `'edge_mask'`).

    Returns:
        (total_loss, component_dict) — component_dict values are Python
        floats (detached), safe for logging without holding onto the graph.
    """
    cfg = config or OrdSpaRLossConfig()
    l_attr = attribute_loss(predictions["attributes"], gt_labels)
    l_rank = ordinal_ranking_loss(predictions["ordinal"], gt_lat, gt_depth, margin=cfg.ranking_margin)
    l_margin = ordinal_margin_loss(predictions["ordinal"], gt_lat, gt_depth, margin=cfg.separation_margin)
    l_occ = occlusion_bce_loss(predictions["occlusion"], gt_occludes, gt_occluded_by, predictions["edge_mask"])
    l_vis = visibility_loss(predictions["visibility"], gt_visibility)

    total = (
        cfg.attribute_weight * l_attr
        + cfg.ranking_weight * l_rank
        + cfg.margin_weight * l_margin
        + cfg.occlusion_weight * l_occ
        + cfg.visibility_weight * l_vis
    )
    components = {
        "attribute": float(l_attr.item()),
        "ranking": float(l_rank.item()),
        "margin": float(l_margin.item()),
        "occlusion": float(l_occ.item()),
        "visibility": float(l_vis.item()),
        "total": float(total.item()),
    }
    return total, components
