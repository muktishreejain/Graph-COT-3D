"""Unit tests for point-cloud geometry shape classifier and arbitration."""

from __future__ import annotations

import numpy as np

from graphspar3d.musep.perception.extent_utils import extent_profile_hint, is_z_collapsed, shape_from_extent, z_xy_axis_ratio
from graphspar3d.musep.perception.fusion import compute_shape_reliable, decide_shape, normalize_probs
from graphspar3d.musep.perception.geometry_shape import classify_shape_from_pointcloud
from graphspar3d.musep.perception.mask_shape import analyze_mask_shape, disambiguate_circular_top
from graphspar3d.musep.perception.shape_thresholds import ShapeGeometryThresholds
from graphspar3d.musep.perception.size_estimator import estimate_size_confidence


def _sphere_points(n: int = 600, radius: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs * radius + np.array([0.0, 0.0, 2.0])


def _cube_points(n: int = 600, side: float = 0.6) -> np.ndarray:
    rng = np.random.default_rng(1)
    faces = []
    for _ in range(n // 6):
        u, v = rng.uniform(-side / 2, side / 2, size=2)
        faces.append([side / 2, u, v])
        faces.append([-side / 2, u, v])
        faces.append([u, side / 2, v])
        faces.append([u, -side / 2, v])
        faces.append([u, v, side / 2])
        faces.append([u, v, -side / 2])
    return np.asarray(faces, dtype=np.float64) + np.array([0.0, 0.0, 2.0])


def _cylinder_points(n: int = 600, radius: float = 0.25, height: float = 1.2) -> np.ndarray:
    rng = np.random.default_rng(2)
    pts = []
    for _ in range(n):
        theta = rng.uniform(0, 2 * np.pi)
        z = rng.uniform(-height / 2, height / 2)
        pts.append([radius * np.cos(theta), radius * np.sin(theta), z + 2.0])
    return np.asarray(pts, dtype=np.float64)


def test_sphere_classified_with_highest_prob():
    pts = _sphere_points()
    shape, conf, probs = classify_shape_from_pointcloud(pts, [0.5, 0.5, 0.5])
    assert shape == "sphere"
    assert probs["sphere"] == max(probs.values())
    assert conf > 0.33


def test_cube_classified_over_cylinder():
    pts = _cube_points()
    shape, _, probs = classify_shape_from_pointcloud(pts, [0.5, 0.5, 0.5])
    assert probs["cube"] > probs["cylinder"]
    assert shape in ("cube", "sphere")


def test_decide_shape_geometry_override_for_obj06_like_case():
    thresholds = ShapeGeometryThresholds(z_collapsed_max=0.38, cylinder_min_z_xy=1.25)
    clf_probs = {"cube": 0.66, "sphere": 0.08, "cylinder": 0.26}
    extent = [0.033411, 0.07717, 0.096975]
    shape, _, reliable, source, _, trace = decide_shape(clf_probs, extent, 0.87, thresholds=thresholds)
    assert shape == "cylinder"
    assert source == "geometry_override"
    assert trace["decision"] == "geometry_override"
    assert reliable is True


def test_decide_shape_abstains_for_obj02_like_case():
    """Low-confidence case: the decision is recorded as an abstention, but the classifier argmax is
    returned as the label (flagged unreliable, uniform probabilities). This is the behaviour used for
    the paper's results; an earlier version returned the label "unknown"."""
    thresholds = ShapeGeometryThresholds(z_collapsed_max=0.38)
    clf_probs = {"cube": 0.55, "sphere": 0.09, "cylinder": 0.36}
    extent = [0.114504, 0.114237, 0.042595]
    shape, _, reliable, source, probs, trace = decide_shape(clf_probs, extent, 0.92, thresholds=thresholds)
    assert shape == "cube"
    assert trace["classifier_argmax"] == "cube"
    assert source == "abstained_low_confidence"
    assert reliable is False
    assert trace["decision"] == "abstained_low_confidence"
    assert len(set(probs.values())) == 1  # uniform: no shape is preferred


def test_classifier_strong_branch():
    thresholds = ShapeGeometryThresholds()
    probs = normalize_probs({"cube": 0.99, "sphere": 0.005, "cylinder": 0.005})
    shape, conf, reliable, source, _, trace = decide_shape(probs, [0.1, 0.1, 0.1], 0.5, thresholds=thresholds)
    assert shape == "cube"
    assert source == "classifier_strong"
    assert conf > 0.9
    assert reliable is True
    assert trace["decision"] == "classifier_strong"


def test_shape_reliable_rescue_with_clean_geometry():
    thresholds = ShapeGeometryThresholds()
    assert compute_shape_reliable(0.15, 0.90, False, thresholds) is True
    assert compute_shape_reliable(0.15, 0.90, True, thresholds) is False
    assert compute_shape_reliable(0.25, 0.5, True, thresholds) is True


def test_z_collapsed_only_when_depth_axis_squashed():
    collapsed_extent = [0.114504, 0.114237, 0.042595]
    cylinder_extent = [0.033411, 0.07717, 0.096975]
    thresholds = ShapeGeometryThresholds(z_collapsed_max=0.38)
    assert is_z_collapsed(collapsed_extent, thresholds=thresholds) is True
    assert is_z_collapsed(cylinder_extent, thresholds=thresholds) is False


def test_circular_top_cylinder_extent_disambiguation():
    assert disambiguate_circular_top([0.05, 0.05, 0.12]) == "cylinder"
    assert disambiguate_circular_top([0.08, 0.08, 0.08]) == "sphere"
    # Cylinder viewed with circular top: in-plane xy similar, depth z thinner.
    assert disambiguate_circular_top([0.133, 0.143, 0.084]) == "cylinder"


def test_mask_circular_top_not_forced_to_cylinder():
    import numpy as np

    yy, xx = np.ogrid[:64, :64]
    circle = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 24 ** 2
    ev = analyze_mask_shape(circle)
    assert ev["top_face"] == "circular"
    assert ev["shape_probs"]["sphere"] > 0.0
    assert ev["shape_probs"]["cylinder"] > 0.0
    assert abs(ev["shape_probs"]["sphere"] - ev["shape_probs"]["cylinder"]) < 0.15


def test_classifier_strong_skips_geometry_when_conf_high():
    thresholds = ShapeGeometryThresholds(strong_classifier_confidence=0.80)
    probs = normalize_probs({"cube": 0.92, "sphere": 0.04, "cylinder": 0.04})
    extent = [0.03, 0.08, 0.10]  # would suggest cylinder
    shape, _, _, source, _, _ = decide_shape(
        probs, extent, 0.9, thresholds=thresholds,
        mask_evidence={"top_face": "circular", "shape_probs": probs, "confidence": 0.9},
        geom_pc_probs={"cube": 0.1, "sphere": 0.1, "cylinder": 0.8},
    )
    assert shape == "cube"
    assert source == "classifier_strong"


def test_large_cyan_cylinder_extent_disambiguation_axis_order():
    """Regression: sorted AABB dims must not be used for circular-top disambiguation."""
    extent = [0.133102, 0.143204, 0.083676]
    assert disambiguate_circular_top(extent) == "cylinder"


def test_extent_profile_hint_cylinder_for_thin_depth_axis():
    extent = [0.133102, 0.143204, 0.083676]
    assert extent_profile_hint(extent) == "cylinder"


def test_obj05_like_ambiguous_classifier_corrected_to_cylinder():
    thresholds = ShapeGeometryThresholds()
    clf_probs = normalize_probs({"cube": 0.5296, "sphere": 0.0105, "cylinder": 0.4599})
    extent = [0.133102, 0.143204, 0.083676]
    # Real SAM mask for this object is oblique (low circularity), matching pipeline obj_05.
    mask_ev = {
        "top_face": "ambiguous",
        "confidence": 0.38,
        "shape_probs": normalize_probs({"cube": 0.34, "sphere": 0.33, "cylinder": 0.33}),
        "circularity": 0.35,
        "rectangularity": 0.42,
    }
    shape, _, reliable, source, _, trace = decide_shape(
        clf_probs, extent, 0.8458, thresholds=thresholds,
        mask_evidence=mask_ev,
        geom_pc_probs={"cube": 0.1905, "sphere": 0.6399, "cylinder": 0.1696},
        depth_std=0.023135,
    )
    assert shape == "cylinder"
    assert source in ("geometry_override", "classifier_geometry_fusion")
    assert trace.get("mask_top_face") == "ambiguous"


def test_low_conf_cylinder_correction_with_circular_mask():
    thresholds = ShapeGeometryThresholds()
    import numpy as np

    yy, xx = np.ogrid[:64, :64]
    circle = ((xx - 32) ** 2 + (yy - 32) ** 2) <= 22 ** 2
    mask_ev = analyze_mask_shape(circle)
    clf_probs = normalize_probs({"cube": 0.72, "sphere": 0.14, "cylinder": 0.14})
    extent = [0.04, 0.04, 0.11]
    shape, _, reliable, source, _, trace = decide_shape(
        clf_probs, extent, 0.88, thresholds=thresholds,
        mask_evidence=mask_ev,
        geom_pc_probs={"cube": 0.2, "sphere": 0.15, "cylinder": 0.65},
    )
    assert shape == "cylinder"
    assert source in ("geometry_override", "classifier_geometry_fusion")
    assert trace.get("mask_top_face") == "circular"


def test_size_confidence_higher_when_far_from_threshold():
    extents = [[0.05, 0.05, 0.05], [0.06, 0.06, 0.06], [2.0, 2.0, 2.0], [2.1, 2.1, 2.1]]
    small_conf = estimate_size_confidence(extents[0], extents)
    mid_conf = estimate_size_confidence(extents[1], extents)
    large_conf = estimate_size_confidence(extents[3], extents)
    assert large_conf >= mid_conf
    assert small_conf >= mid_conf or large_conf > small_conf
