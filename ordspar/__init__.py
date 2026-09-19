"""OrdSpaR — trainable Ordinal Scene Graph Learner.

Replaces the heuristic scene graph builder (`graph/scene_graph_builder.py`)
with a trainable Relation-Aware Graph Transformer, while preserving the
exact node/edge JSON schema consumed by the symbolic executor
(`core/scene_graph_io.py`, `reasoning/graph_executor.py`).

Modules are added incrementally; see each file's docstring for its stage.
"""

from ordspar.edge_encoder import (
    EDGE_FEATURE_DIM,
    EdgeEncoder,
    EdgeEncoderConfig,
    build_edge_encoder_inputs,
    build_self_edge_mask,
    compute_pairwise_geometry_features,
)
from ordspar.graph_transformer import (
    GraphTransformerConfig,
    GraphTransformerLayer,
    MultiHeadEdgeBiasedAttention,
    RelationAwareGraphTransformer,
)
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
from ordspar.symbolic_decoder import (
    SymbolicDecoder,
    SymbolicDecoderConfig,
    decode_attributes,
    decode_directional_relations,
    decode_occlusion_edges,
    decode_visibility,
)
from ordspar.node_encoder import (
    GEOM_FEATURE_DIM,
    NodeEncoder,
    NodeEncoderConfig,
    ObjectFeatureBundle,
    build_node_encoder_inputs,
    normalize_geometry_features,
)
from ordspar.model import OrdSpaRModelConfig, OrdSpaRSceneGraphModel
from ordspar.pipeline_adapter import build_object_feature_bundles, dict_to_networkx, load_object_feature_bundles
from ordspar.dataset import (
    OrdSpaRSceneDataset,
    SceneSample,
    collate_scene_sample,
    encode_targets,
    find_run_image_dirs,
    match_by_bbox_center,
    match_bundles_to_gt,
)
from ordspar.losses import (
    OrdSpaRLossConfig,
    attribute_loss,
    compute_total_loss,
    occlusion_bce_loss,
    ordinal_margin_loss,
    ordinal_ranking_loss,
    visibility_loss,
)

__all__ = [
    "GEOM_FEATURE_DIM",
    "NodeEncoder",
    "NodeEncoderConfig",
    "ObjectFeatureBundle",
    "build_node_encoder_inputs",
    "normalize_geometry_features",
    "EDGE_FEATURE_DIM",
    "EdgeEncoder",
    "EdgeEncoderConfig",
    "build_edge_encoder_inputs",
    "build_self_edge_mask",
    "compute_pairwise_geometry_features",
    "GraphTransformerConfig",
    "GraphTransformerLayer",
    "MultiHeadEdgeBiasedAttention",
    "RelationAwareGraphTransformer",
    "CLEVR_SIZES",
    "AttributeHead",
    "AttributeHeadConfig",
    "OcclusionHead",
    "OcclusionHeadConfig",
    "OrdinalHead",
    "OrdinalHeadConfig",
    "PredictionHeads",
    "PredictionHeadsConfig",
    "VisibilityHead",
    "VisibilityHeadConfig",
    "SymbolicDecoder",
    "SymbolicDecoderConfig",
    "decode_attributes",
    "decode_directional_relations",
    "decode_occlusion_edges",
    "decode_visibility",
    "OrdSpaRModelConfig",
    "OrdSpaRSceneGraphModel",
    "build_object_feature_bundles",
    "dict_to_networkx",
    "load_object_feature_bundles",
    "OrdSpaRSceneDataset",
    "SceneSample",
    "collate_scene_sample",
    "encode_targets",
    "find_run_image_dirs",
    "match_by_bbox_center",
    "match_bundles_to_gt",
    "OrdSpaRLossConfig",
    "attribute_loss",
    "compute_total_loss",
    "occlusion_bce_loss",
    "ordinal_margin_loss",
    "ordinal_ranking_loss",
    "visibility_loss",
]
