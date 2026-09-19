"""Unit tests for ordspar.dataset — Stage 8 of the OrdSpaR integration."""

from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image

from ordspar.dataset import (
    OrdSpaRSceneDataset,
    encode_targets,
    match_bundles_to_gt,
)
from ordspar.node_encoder import ObjectFeatureBundle


class _StubDinov2Encoder:
    embed_dim = 768

    def encode_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        rng = np.random.RandomState(int(crop_rgb.sum()) % (2**31))
        return rng.randn(self.embed_dim).astype(np.float32)


def _make_bundle(obj_id, bbox) -> ObjectFeatureBundle:
    return ObjectFeatureBundle(
        object_id=obj_id,
        dino_feature=np.zeros(768, dtype=np.float32),
        centroid=[0.0, 0.0, 0.0],
        extent=[0.5, 0.5, 0.5],
        bbox=bbox,
        mask_area=1000.0,
        depth_std=0.01,
        visibility_ratio=1.0,
        detection_confidence=0.9,
    )


# ── match_bundles_to_gt ───────────────────────────────────────────────────────


def test_match_bundles_to_gt_exact_alignment():
    bundles = [_make_bundle("p0", [0, 0, 10, 10]), _make_bundle("p1", [100, 100, 110, 110])]
    gt_nodes = [{"id": "obj_00", "bbox": [100, 100, 110, 110]}, {"id": "obj_01", "bbox": [0, 0, 10, 10]}]
    matches = match_bundles_to_gt(bundles, gt_nodes, max_dist_px=5.0)
    matches_dict = dict(matches)
    assert matches_dict[0] == 1  # p0 (near 0,0) matches obj_01 (also near 0,0)
    assert matches_dict[1] == 0  # p1 (near 100,100) matches obj_00


def test_match_bundles_to_gt_respects_threshold():
    bundles = [_make_bundle("p0", [0, 0, 10, 10])]
    gt_nodes = [{"id": "obj_00", "bbox": [500, 500, 510, 510]}]  # far away
    matches = match_bundles_to_gt(bundles, gt_nodes, max_dist_px=28.0)
    assert matches == []


def test_match_bundles_to_gt_greedy_uniqueness():
    """Two predicted objects near the same GT object -> only the closer one matches."""
    bundles = [_make_bundle("p0", [0, 0, 10, 10]), _make_bundle("p1", [1, 1, 11, 11])]
    gt_nodes = [{"id": "obj_00", "bbox": [0, 0, 10, 10]}]
    matches = match_bundles_to_gt(bundles, gt_nodes, max_dist_px=28.0)
    assert len(matches) == 1
    assert matches[0][0] == 0  # p0 is the exact match, closer than p1


# ── encode_targets ────────────────────────────────────────────────────────────


def test_encode_targets_shapes_and_values():
    from ordspar.dataset import SceneSample

    gt_nodes = [
        {"id": "obj_00", "color": "red", "shape": "cube", "material": "rubber", "size": "large", "centroid": [1.0, 0.0, 2.0]},
        {"id": "obj_01", "color": "blue", "shape": "sphere", "material": "metal", "size": "small", "centroid": [-1.0, 0.0, 0.5]},
    ]
    sample = SceneSample(
        image_dir=None,
        bundles=[_make_bundle("p0", [0, 0, 1, 1]), _make_bundle("p1", [1, 1, 2, 2])],
        gt_nodes=gt_nodes,
        gt_adjacency={(0, 1): {"occludes"}, (1, 0): {"occluded_by"}},
        image_size=(100, 100),
        gt_visibility=[0.9, 0.3],
    )
    targets = encode_targets(sample)
    assert targets["attributes"]["shape"].tolist() == [0, 1]  # cube=0, sphere=1 per CLEVR_SHAPES order
    assert targets["lat"].tolist() == [1.0, -1.0]
    assert targets["depth"].tolist() == [2.0, 0.5]
    assert targets["occludes"][0, 1].item() == 1.0
    assert targets["occluded_by"][1, 0].item() == 1.0
    assert targets["occludes"][1, 0].item() == 0.0
    assert torch.allclose(targets["visibility"], torch.tensor([0.9, 0.3]))


def test_encode_targets_unknown_attribute_falls_back_to_index_zero():
    from ordspar.dataset import SceneSample

    gt_nodes = [{"id": "obj_00", "color": "unknown", "shape": "cube", "material": "rubber", "size": "large", "centroid": [0, 0, 0]}]
    sample = SceneSample(
        image_dir=None, bundles=[_make_bundle("p0", [0, 0, 1, 1])], gt_nodes=gt_nodes,
        gt_adjacency={}, image_size=(100, 100), gt_visibility=[1.0],
    )
    targets = encode_targets(sample)
    assert targets["attributes"]["color"].tolist() == [0]


# ── OrdSpaRSceneDataset end-to-end (on a synthetic run directory) ───────────


def _write_run_fixture(tmp_path):
    image_dir = tmp_path / "image_000000"
    masks_dir = image_dir / "01_masks"
    geometry_dir = image_dir / "03_geometry"
    crops_dir = masks_dir / "masks" / "crops"
    crops_dir.mkdir(parents=True)
    geometry_dir.mkdir(parents=True)

    objects = {
        "obj_0": {
            "id": "obj_0", "label": "object", "centroid": [1.0, 0.0, 2.0], "extent": [0.5, 0.5, 0.5],
            "visibility_estimate": 0.9, "num_points": 800, "bbox": [10.0, 10.0, 60.0, 60.0],
            "fallback_used": False, "geometry_reliability": 0.9, "depth_std": 0.02, "scale_is_metric": False,
        },
        "obj_1": {
            "id": "obj_1", "label": "object", "centroid": [-1.0, 0.0, 0.5], "extent": [0.5, 0.5, 0.5],
            "visibility_estimate": 0.9, "num_points": 800, "bbox": [100.0, 100.0, 150.0, 150.0],
            "fallback_used": False, "geometry_reliability": 0.9, "depth_std": 0.02, "scale_is_metric": False,
        },
    }
    (geometry_dir / "objects_3d.json").write_text(json.dumps({"objects": objects}), encoding="utf-8")

    masks = [
        {"id": "obj_0", "mask_area": 1000, "area": 1000, "bbox": objects["obj_0"]["bbox"], "sam_score": 0.9,
         "mask_path": "masks/obj_0_mask.png", "crop_path": "masks/crops/obj_0_crop.png", "label": "object"},
        {"id": "obj_1", "mask_area": 1000, "area": 1000, "bbox": objects["obj_1"]["bbox"], "sam_score": 0.9,
         "mask_path": "masks/obj_1_mask.png", "crop_path": "masks/crops/obj_1_crop.png", "label": "object"},
    ]
    (masks_dir / "masks.json").write_text(json.dumps({"masks": masks, "image_size": [200, 200]}), encoding="utf-8")
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(crops_dir / "obj_0_crop.png")
    Image.new("RGB", (32, 32), color=(40, 50, 60)).save(crops_dir / "obj_1_crop.png")

    gt_graph = {
        "nodes": [
            {"id": "gt_00", "label": "x", "color": "red", "shape": "cube", "material": "rubber", "size": "large",
             "centroid": [1.0, 0.0, 2.0], "bbox": objects["obj_0"]["bbox"], "confidence": {"existence": 1.0}},
            {"id": "gt_01", "label": "y", "color": "blue", "shape": "sphere", "material": "metal", "size": "small",
             "centroid": [-1.0, 0.0, 0.5], "bbox": objects["obj_1"]["bbox"], "confidence": {"existence": 1.0}},
        ],
        "edges": [{"source": "gt_00", "target": "gt_01", "relation": "left_of", "confidence": 1.0}],
    }
    (image_dir / "gt_scene_graph.json").write_text(json.dumps(gt_graph), encoding="utf-8")
    return tmp_path


def test_ordspar_scene_dataset_end_to_end(tmp_path):
    run_root = _write_run_fixture(tmp_path)
    dataset = OrdSpaRSceneDataset([run_root], _StubDinov2Encoder())
    assert len(dataset) == 1

    sample = dataset[0]
    assert sample is not None
    assert len(sample.bundles) == 2
    assert len(sample.gt_nodes) == 2
    assert sample.gt_adjacency  # left_of edge should have matched through
    assert len(sample.gt_visibility) == 2

    targets = encode_targets(sample)
    assert targets["lat"].shape == (2,)
    assert targets["attributes"]["shape"].shape == (2,)


def test_ordspar_scene_dataset_raises_when_no_runs_found(tmp_path):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    try:
        OrdSpaRSceneDataset([empty_root], _StubDinov2Encoder())
        assert False, "expected ValueError for a run root with no usable image dirs"
    except ValueError:
        pass
