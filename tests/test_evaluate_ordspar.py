"""Integration tests for evaluate_ordspar.py — Stage 9 of the OrdSpaR integration."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_spec = importlib.util.spec_from_file_location("evaluate_ordspar", PROJECT_ROOT / "evaluate_ordspar.py")
evaluate_ordspar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate_ordspar)

from ordspar.model import OrdSpaRSceneGraphModel
from ordspar.symbolic_decoder import SymbolicDecoder
from uncertainty.metrics import compute_uncertainty_metrics


class _StubDinov2Encoder:
    embed_dim = 768

    def encode_crop(self, crop_rgb: np.ndarray) -> np.ndarray:
        rng = np.random.RandomState(int(crop_rgb.sum()) % (2**31))
        return rng.randn(self.embed_dim).astype(np.float32)


def _write_run_fixture(tmp_path, num_images=2):
    run_root = tmp_path / "run"
    for img_idx in range(num_images):
        image_dir = run_root / f"image_{img_idx:06d}"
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
            "edges": [
                {"source": "gt_00", "target": "gt_01", "relation": "left_of", "confidence": 1.0},
                {"source": "gt_01", "target": "gt_00", "relation": "right_of", "confidence": 1.0},
            ],
        }
        (image_dir / "gt_scene_graph.json").write_text(json.dumps(gt_graph), encoding="utf-8")
        Image.new("RGB", (200, 200)).save(image_dir / "image.png")

    return run_root


def test_generate_predictions_writes_expected_layout(tmp_path):
    run_root = _write_run_fixture(tmp_path, num_images=2)
    output_root = tmp_path / "eval_out"

    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel().eval()
    decoder = SymbolicDecoder()

    written = evaluate_ordspar.generate_predictions(run_root, output_root, model, decoder, _StubDinov2Encoder())
    assert len(written) == 2

    for out_dir in written:
        assert (out_dir / "scene_graph.json").exists()
        assert (out_dir / "gt_scene_graph.json").exists()
        pred = json.loads((out_dir / "scene_graph.json").read_text(encoding="utf-8"))
        assert pred["num_nodes"] == 2
        gt = json.loads((out_dir / "gt_scene_graph.json").read_text(encoding="utf-8"))
        assert gt["nodes"][0]["id"] == "gt_00"  # confirms it's the real GT copy, not overwritten


def test_generate_predictions_raises_when_no_usable_dirs(tmp_path):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    model = OrdSpaRSceneGraphModel().eval()
    decoder = SymbolicDecoder()
    try:
        evaluate_ordspar.generate_predictions(empty_root, tmp_path / "out", model, decoder, _StubDinov2Encoder())
        assert False, "expected ValueError for a run root with no usable image dirs"
    except ValueError:
        pass


def test_collect_calibration_pairs_matches_and_scores_correctness(tmp_path):
    run_root = _write_run_fixture(tmp_path, num_images=1)
    output_root = tmp_path / "eval_out"
    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel().eval()
    decoder = SymbolicDecoder()
    written = evaluate_ordspar.generate_predictions(run_root, output_root, model, decoder, _StubDinov2Encoder())

    pairs = evaluate_ordspar.collect_calibration_pairs(written)
    assert set(pairs.keys()) == {"color", "shape", "material", "size", "relation"}
    for attr in ("color", "shape", "material", "size"):
        confidences, correct = pairs[attr]
        assert len(confidences) == 2  # 2 matched nodes per image, 1 image
        assert len(correct) == 2
        assert all(0.0 <= c <= 1.0 for c in confidences)

    relation_confidences, relation_correct = pairs["relation"]
    assert len(relation_confidences) == len(relation_correct)
    # feed straight into the real, unmodified uncertainty metrics function
    report = compute_uncertainty_metrics(pairs["shape"][0], pairs["shape"][1])
    assert set(report.keys()) == {"ece", "brier_score", "nll", "auroc", "num_samples"}
    assert report["num_samples"] == 2


def test_collect_calibration_pairs_empty_when_no_pred_dirs():
    pairs = evaluate_ordspar.collect_calibration_pairs([])
    assert all(confidences == [] and correct == [] for confidences, correct in pairs.values())


def test_unmodified_sg_quality_eval_pipeline_runs_against_ordspar_output(tmp_path):
    """The strongest fidelity check for Stage 9: the existing, completely
    unmodified sg_quality_eval.pipeline.main() must run end-to-end against
    OrdSpaR's decoded predictions with zero code changes."""
    run_root = _write_run_fixture(tmp_path, num_images=1)
    output_root = tmp_path / "eval_out"

    torch.manual_seed(0)
    model = OrdSpaRSceneGraphModel().eval()
    decoder = SymbolicDecoder()
    evaluate_ordspar.generate_predictions(run_root, output_root, model, decoder, _StubDinov2Encoder())

    from sg_quality_eval.pipeline import main as sg_quality_eval_main

    results_dir = tmp_path / "results"
    sg_quality_eval_main(["--root", str(output_root), "--output-dir", str(results_dir)])

    assert (results_dir / "metrics" / "ged_summary.json").exists()
    assert (results_dir / "metrics" / "consistency_summary.json").exists()
    assert (results_dir / "metrics" / "executability_summary.json").exists()

    ged_summary = json.loads((results_dir / "metrics" / "ged_summary.json").read_text(encoding="utf-8"))
    assert "mean_ged" in ged_summary or len(ged_summary) > 0
