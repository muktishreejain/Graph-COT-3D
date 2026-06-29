"""Unit tests for canonical CLEVR object labeling."""

from __future__ import annotations

import bootstrap  # noqa: F401

import unittest

from utils.object_labeling import (
    LabelValidationError,
    canonicalize_object_label,
    extract_phrase_candidates,
    validate_canonical_label,
)


class TestObjectLabeling(unittest.TestCase):
    def _canonical(
        self,
        raw: str,
        expected: str,
        *,
        extent: list[float] | None = None,
        bbox: list[float] | None = None,
        scene_bbox_areas: list[float] | None = None,
    ) -> None:
        if extent is None:
            extent = [0.08, 0.08, 0.18] if "cylinder" in expected else [0.12, 0.12, 0.13]
        if raw == "blue":
            extent = [0.15, 0.19, 0.58]
        label = canonicalize_object_label(
            raw,
            extent=extent,
            bbox=bbox or [0.0, 0.0, 100.0, 100.0],
            scene_bbox_areas=scene_bbox_areas or [10000.0, 4000.0],
        )
        self.assertEqual(label, expected)
        validate_canonical_label(label)

    def test_merged_shape_labels(self) -> None:
        self._canonical("purple cube purple cylinder", "large purple cylinder")
        self._canonical("green cube green cylinder", "large green cylinder")
        self._canonical("green cube green green cylinder", "large green cylinder")

    def test_conflicting_size_and_color(self) -> None:
        self._canonical("large sphere small sphere", "large unknown sphere")
        self._canonical("yellow cube brown cube", "large brown cube")

    def test_simple_labels(self) -> None:
        self._canonical("purple sphere", "large purple sphere")
        self._canonical("small sphere", "small unknown sphere")
        self._canonical("cyan cube", "large cyan cube")
        self._canonical("blue", "large blue cylinder")

    def test_crop_color_override(self) -> None:
        label = canonicalize_object_label(
            "purple cube purple cylinder",
            color="purple",
            shape="cylinder",
            extent=[0.08, 0.08, 0.20],
            bbox=[0.0, 0.0, 80.0, 120.0],
            scene_bbox_areas=[6400.0, 9600.0],
        )
        self.assertEqual(label, "large purple cylinder")
        validate_canonical_label(label)

    def test_small_bbox_infers_small_size(self) -> None:
        label = canonicalize_object_label(
            "sphere",
            extent=[0.05, 0.05, 0.06],
            bbox=[0.0, 0.0, 40.0, 40.0],
            scene_bbox_areas=[1600.0, 10000.0, 9000.0],
        )
        self.assertTrue(label.startswith("small "))

    def test_phrase_extraction(self) -> None:
        candidates = extract_phrase_candidates("purple cube purple cylinder")
        self.assertEqual([c.shape for c in candidates], ["cube", "cylinder"])

    def test_validate_rejects_concatenated_shapes(self) -> None:
        with self.assertRaises(LabelValidationError):
            validate_canonical_label("large green cube sphere")


if __name__ == "__main__":
    unittest.main()
