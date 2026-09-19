"""
OrdSpaR — Assembled Model
============================
Wires NodeEncoder -> EdgeEncoder -> RelationAwareGraphTransformer ->
PredictionHeads into one nn.Module, plus checkpoint I/O (mirroring the
save/load convention already used in
`models/shape_training.py::Dinov2ShapeModel`) and a narrow
"recompute directional relations only" entry point.

The Symbolic Decoder (`ordspar/symbolic_decoder.py`) is deliberately NOT a
submodule here — it has no learned parameters, so it's passed in
separately to `infer_scene_graph` rather than folded into the nn.Module.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ordspar.edge_encoder import EdgeEncoder, EdgeEncoderConfig, build_edge_encoder_inputs
from ordspar.graph_transformer import GraphTransformerConfig, RelationAwareGraphTransformer
from ordspar.heads import PredictionHeads, PredictionHeadsConfig
from ordspar.node_encoder import NodeEncoder, NodeEncoderConfig, ObjectFeatureBundle, build_node_encoder_inputs
from ordspar.symbolic_decoder import SymbolicDecoder, SymbolicDecoderConfig, decode_directional_relations


@dataclass
class OrdSpaRModelConfig:
    node_encoder: NodeEncoderConfig = field(default_factory=NodeEncoderConfig)
    edge_encoder: EdgeEncoderConfig = field(default_factory=EdgeEncoderConfig)
    graph_transformer: GraphTransformerConfig = field(default_factory=GraphTransformerConfig)
    heads: PredictionHeadsConfig = field(default_factory=PredictionHeadsConfig)


class OrdSpaRSceneGraphModel(nn.Module):
    """The full trainable OrdSpaR module: one scene's object bundles in,
    raw per-node/per-edge predictions out. Pairs with `SymbolicDecoder`
    (stateless) for end-to-end `scene_graph.json`-schema inference."""

    def __init__(self, config: Optional[OrdSpaRModelConfig] = None):
        super().__init__()
        self.config = config or OrdSpaRModelConfig()
        cfg = self.config
        self.node_encoder = NodeEncoder(cfg.node_encoder)
        self.edge_encoder = EdgeEncoder(cfg.edge_encoder)
        self.graph_transformer = RelationAwareGraphTransformer(cfg.graph_transformer)
        self.heads = PredictionHeads(cfg.heads)

    @classmethod
    def from_dinov2_encoder(
        cls,
        dinov2_encoder,
        config: Optional[OrdSpaRModelConfig] = None,
    ) -> "OrdSpaRSceneGraphModel":
        """Construct a fresh (untrained) model whose NodeEncoder's `dino_dim`
        matches the ACTUAL loaded DINOv2 checkpoint's hidden size (e.g. 768
        for ViT-B, 1024 for ViT-L) — `NodeEncoderConfig`'s default of 768
        must never be assumed blindly, since different DINOv2 checkpoints
        report different `embed_dim`. `dinov2_encoder` must already have
        `load_model()` called so `.embed_dim` reflects the real checkpoint
        (duck-typed: any object exposing `.embed_dim` works, e.g. a stub in
        tests). Use `load_checkpoint()` instead once a trained checkpoint
        exists — its saved config already carries the correct `dino_dim`.
        """
        config = config or OrdSpaRModelConfig()
        node_cfg = dataclasses.replace(config.node_encoder, dino_dim=dinov2_encoder.embed_dim)
        config = dataclasses.replace(config, node_encoder=node_cfg)
        return cls(config)

    def forward(
        self,
        bundles: Sequence[ObjectFeatureBundle],
        image_width: float,
        image_height: float,
    ) -> Dict[str, object]:
        """One scene -> raw predictions dict, plus the edge validity mask
        (needed by the Symbolic Decoder's occlusion-edge decoding)."""
        device = next(self.parameters()).device
        dino_t, geom_t = build_node_encoder_inputs(bundles, image_width, image_height, device=device)
        node_emb = self.node_encoder(dino_t, geom_t)

        raw_edge_feats, edge_mask = build_edge_encoder_inputs(bundles, device=device)
        edge_emb = self.edge_encoder(raw_edge_feats)

        node_emb, edge_emb = self.graph_transformer(node_emb, edge_emb, edge_mask)
        predictions = self.heads(node_emb, edge_emb)
        predictions["edge_mask"] = edge_mask
        return predictions

    def infer_scene_graph(
        self,
        bundles: Sequence[ObjectFeatureBundle],
        image_width: float,
        image_height: float,
        decoder: SymbolicDecoder,
        image_path: str = "",
        graph_image: str = "",
    ) -> dict:
        """Full inference: forward pass + deterministic symbolic decoding.
        Wrap the call site in `torch.no_grad()` for inference use."""
        predictions = self(bundles, image_width, image_height)
        return decoder.decode(
            bundles,
            predictions["attributes"],
            predictions["ordinal"],
            predictions["visibility"],
            predictions["occlusion"],
            predictions["edge_mask"],
            image_path=image_path,
            graph_image=graph_image,
        )

    def recompute_directional_relations(
        self,
        bundles: Sequence[ObjectFeatureBundle],
        image_width: float,
        image_height: float,
        decoder_config: Optional[SymbolicDecoderConfig] = None,
    ) -> Tuple[List[Tuple[str, str, str, float]], torch.Tensor]:
        """Re-run NodeEncoder -> EdgeEncoder -> RelationAwareGraphTransformer
        -> OrdinalHead on (possibly mutated) cached bundles and
        deterministically decode ONLY left_of/right_of/front_of/behind.

        This is the narrow operation counterfactual mutation needs (see
        `graph/relation_recompute.py`): SAM2/VGGT/DINOv2 are never invoked
        here — `bundles` must already carry their cached, frozen features
        (only centroid/bbox may have been mutated by e.g. `move_node`).
        Because `phi_lat`/`phi_depth` are context-dependent (Stage 4), a
        full-scene forward pass is required even though only one node
        moved — there is no cheaper per-node shortcut.
        """
        predictions = self(bundles, image_width, image_height)
        object_ids = [b.object_id for b in bundles]
        # `_node_pair_confidence` inside decode_directional_relations only reads
        # confidence.geometry/confidence.existence; detection_confidence is the
        # closest available proxy for both (see ordspar/symbolic_decoder.py).
        node_dicts = {
            oid: {
                "confidence": {
                    "geometry": float(b.detection_confidence),
                    "existence": float(b.detection_confidence),
                }
            }
            for oid, b in zip(object_ids, bundles)
        }
        edges = decode_directional_relations(predictions["ordinal"], object_ids, node_dicts, decoder_config)
        return edges, predictions["ordinal"]

    # ── Checkpoint I/O (mirrors models/shape_training.py::Dinov2ShapeModel) ──

    def save_checkpoint(self, path: Path, *, epoch: int = 0, extra: Optional[dict] = None) -> None:
        payload = {
            "model_state_dict": self.state_dict(),
            "config": self.config,
            "epoch": epoch,
        }
        if extra:
            payload.update(extra)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(cls, path: Path, map_location: str = "cpu") -> "OrdSpaRSceneGraphModel":
        payload = torch.load(Path(path), map_location=map_location, weights_only=False)
        model = cls(payload.get("config"))
        model.load_state_dict(payload["model_state_dict"])
        return model
