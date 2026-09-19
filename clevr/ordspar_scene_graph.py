"""
JOURNAL EXTENSION — OrdSpaR scene-graph substitution for CLEVR evaluation.

Bridges a completed Stage01-05 pipeline run directory (produced by
`clevr.image_runner.run_perception_pipeline`, i.e. `main.run_pipeline`) to
OrdSpaR (`ordspar/`) inference, so `evaluate_clevr_questions_ordspar.py` can
answer the exact same benchmark questions against a *learned* 3D scene
graph instead of the conference version's heuristic
`graph.scene_graph_builder.SceneGraphBuilder` one.

Perception (SAM2/DINOv2-attributes/VGGT, Stages 01-04) is untouched and
shared between both backends — only the scene-graph *construction* step
(Stage 05) is swapped. `SymbolicDecoder.decode()` already emits the same
schema `SceneGraphBuilder.to_dict()` does (see `ordspar/symbolic_decoder.py`
module docstring), so `reasoning.graph_reasoner.GraphReasoner` and every
downstream consumer run unmodified on the result.
"""

from __future__ import annotations

from pathlib import Path

from models.dinov2_encoder import Dinov2Encoder
from ordspar.model import OrdSpaRSceneGraphModel
from ordspar.pipeline_adapter import load_object_feature_bundles
from ordspar.symbolic_decoder import SymbolicDecoder


def build_ordspar_scene_graph(
    run_dir: Path,
    dinov2_encoder: Dinov2Encoder,
    model: OrdSpaRSceneGraphModel,
    decoder: SymbolicDecoder,
    image_path: str = "",
) -> dict:
    """Read a completed run's cached Stage01-04 artifacts and produce an
    OrdSpaR-backed `scene_graph.json`-schema dict — the drop-in replacement
    for `pipe["scene_graph"]` in `clevr.image_runner.run_perception_pipeline`'s
    return value.

    Raises FileNotFoundError if the run directory doesn't have the required
    Stage01/03 artifacts (should not happen for a run produced by
    `run_perception_pipeline`, which always executes Stages 01-04 first).
    """
    run_dir = Path(run_dir)
    objects_3d_path = run_dir / "03_geometry" / "objects_3d.json"
    masks_dir = run_dir / "01_masks"
    if not objects_3d_path.exists():
        raise FileNotFoundError(f"objects_3d.json not found: {objects_3d_path}")

    bundles, (image_width, image_height) = load_object_feature_bundles(
        objects_3d_path, masks_dir, dinov2_encoder,
    )
    if not bundles:
        return {
            "image_path": image_path,
            "nodes": [],
            "edges": [],
            "num_nodes": 0,
            "num_edges": 0,
            "graph_image": "",
        }

    import torch

    with torch.no_grad():
        return model.infer_scene_graph(
            bundles, float(image_width), float(image_height), decoder, image_path=image_path,
        )
