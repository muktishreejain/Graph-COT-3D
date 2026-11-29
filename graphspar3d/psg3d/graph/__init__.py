"""
FINAL_FULL_PIPELINE — Graph Module
====================================
Builds a 3D scene graph (NetworkX) from Stage 4 object properties.

Node features:   CLIP embedding, color, shape, material, x, y, z, w, h, d, visibility
Edge features:   distance, depth_difference, overlap_ratio, occlusion_score, relative_angle
Relations:       behind, front_of, left_of, right_of, overlap, occluded_by
"""

from .scene_graph_builder import SceneGraphBuilder

__all__ = ["SceneGraphBuilder"]
