"""
CLEVR attribute classifier — DINOv2 shape + color + material + size.
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from graphspar3d.musep.models.color_classifier import Dinov2ColorClassifier
from graphspar3d.musep.models.material_classifier import Dinov2MaterialClassifier
from graphspar3d.musep.models.shape_classifier import Dinov2ShapeClassifier, save_shape_debug
from graphspar3d.utils.object_labeling import CLEVR_COLORS, CLEVR_SHAPES

logger = logging.getLogger(__name__)

CLEVR_MATERIALS = frozenset({"metal", "rubber"})


@dataclass
class AttributePrediction:
    id: str
    object_name: str
    shape: str
    color: str
    material: str
    size: str
    confidence: float
    confidence_components: Optional[dict] = None
    shape_source: str = "dinov2"
    shape_confidence: float = 0.0
    shape_probabilities: Optional[dict] = None
    top2_margin: float = 0.0
    color_prediction: str = ""
    color_confidence: float = 0.0
    color_reliable: bool = False
    material_prediction: str = ""
    material_confidence: float = 0.0
    material_reliable: bool = False
    classifier_shape: str = ""
    size_prediction: str = ""
    size_confidence: float = 0.0

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "object_name": self.object_name,
            "shape": self.shape,
            "classifier_shape": self.classifier_shape or self.shape,
            "shape_confidence": round(float(self.shape_confidence), 4),
            "shape_source": self.shape_source,
            "color": self.color,
            "color_prediction": self.color_prediction or self.color,
            "color_confidence": round(float(self.color_confidence), 4),
            "color_reliable": self.color_reliable,
            "material": self.material,
            "material_prediction": self.material_prediction or self.material,
            "material_confidence": round(float(self.material_confidence), 4),
            "material_reliable": self.material_reliable,
            "size": self.size,
            "size_prediction": self.size_prediction or self.size,
            "size_confidence": round(float(self.size_confidence), 4),
            "confidence": self.confidence_components or {"overall": round(float(self.confidence), 4)},
        }
        if self.shape_probabilities:
            d["shape_probabilities"] = self.shape_probabilities
        d["top2_margin"] = round(float(self.top2_margin), 4)
        return d


class Dinov2AttributeClassifier:
    """SAM crop → DINOv2 shape + color + material classifiers."""

    def __init__(
        self,
        dinov2_path: str = "checkpoints/dinov2_vitb14",
        shape_checkpoint: Optional[str | Path] = None,
        color_checkpoint: Optional[str | Path] = None,
        material_checkpoint: Optional[str | Path] = None,
        device: str = "cuda",
        small_bbox_ratio: float = 0.65,
        debug_dir: Optional[Path] = None,
        color_reliable_threshold: float = 0.55,
        material_reliable_threshold: float = 0.55,
        predict_material: bool = False,
    ):
        self.dinov2_path = Path(dinov2_path)
        self.shape_checkpoint = Path(shape_checkpoint) if shape_checkpoint else None
        self.color_checkpoint = Path(color_checkpoint) if color_checkpoint else None
        self.material_checkpoint = Path(material_checkpoint) if material_checkpoint else None
        self.device = device
        self.small_bbox_ratio = small_bbox_ratio
        self.debug_dir = Path(debug_dir) if debug_dir else None
        self.color_reliable_threshold = color_reliable_threshold
        self.material_reliable_threshold = material_reliable_threshold
        self.predict_material = predict_material
        self._shape_clf: Optional[Dinov2ShapeClassifier] = None
        self._color_clf: Optional[Dinov2ColorClassifier] = None
        self._material_clf: Optional[Dinov2MaterialClassifier] = None
        self._shape_debug: Dict[str, dict] = {}
        self._color_eval: Dict[str, dict] = {}
        self._material_eval: Dict[str, dict] = {}

    def load_model(self) -> None:
        self._shape_clf = Dinov2ShapeClassifier(
            checkpoint_dir=self.dinov2_path,
            shape_checkpoint=self.shape_checkpoint,
            device=self.device,
        )
        self._shape_clf.load_model()
        self._color_clf = Dinov2ColorClassifier(
            checkpoint_dir=self.dinov2_path,
            color_checkpoint=self.color_checkpoint,
            device=self.device,
            reliable_threshold=self.color_reliable_threshold,
        )
        self._color_clf.load_model(encoder=self._shape_clf._encoder)
        if self.predict_material:
            self._material_clf = Dinov2MaterialClassifier(
                checkpoint_dir=self.dinov2_path,
                material_checkpoint=self.material_checkpoint,
                device=self.device,
                reliable_threshold=self.material_reliable_threshold,
            )
            self._material_clf.load_model(encoder=self._shape_clf._encoder)

    def unload_model(self) -> None:
        if self._shape_clf:
            self._shape_clf.unload_model()
        self._shape_clf = None
        self._color_clf = None
        self._material_clf = None

    def predict_one(
        self,
        obj_id: str,
        crop_rgb: np.ndarray,
        bbox: Sequence[float],
        scene_bbox_areas: Sequence[float],
        crop_mask: Optional[np.ndarray] = None,
        mask_area: int = 0,
    ) -> AttributePrediction:
        if self._shape_clf is None or self._color_clf is None:
            raise RuntimeError("Call load_model() first.")

        color_out = self._color_clf.predict(crop_rgb, crop_mask=crop_mask)
        self._color_eval[obj_id] = color_out
        color = color_out["color_prediction"]
        color_conf = float(color_out["color_confidence"])
        if color not in CLEVR_COLORS:
            color = "gray"
            color_conf = 0.35

        if self.predict_material and self._material_clf is not None:
            mat_out = self._material_clf.predict(crop_rgb)
            self._material_eval[obj_id] = mat_out
            material = mat_out["material_prediction"]
            mat_conf = float(mat_out["material_confidence"])
            if material not in CLEVR_MATERIALS:
                material = "rubber"
        else:
            material = "unknown"
            mat_conf = 0.0

        shape_out = self._shape_clf.predict_raw(crop_rgb)
        self._shape_debug[obj_id] = shape_out
        classifier_shape = shape_out["shape"]
        shape = classifier_shape
        shape_conf = shape_out["shape_confidence"]
        if shape not in CLEVR_SHAPES:
            probs = shape_out.get("shape_probabilities") or {}
            shape = max(probs, key=probs.get) if probs else "cube"
            shape_conf = round(float(shape_out.get("top2_margin", 0.33)), 4)

        from graphspar3d.musep.perception.size_score import estimate_size_from_3d_extent, lateral_metric_size
        from graphspar3d.utils.object_labeling import infer_size_from_bbox
        bbox_extent = [bbox[2] - bbox[0], bbox[3] - bbox[1], 1.0]
        size, size_conf = estimate_size_from_3d_extent(
            bbox_extent,
            [lateral_metric_size(bbox_extent)],
            cluster_mode="scene_two_cluster",
        )
        if not mask_area:
            size = infer_size_from_bbox(bbox, scene_bbox_areas, small_ratio=self.small_bbox_ratio)

        conf_parts = [shape_conf, color_conf, size_conf]
        if self.predict_material:
            conf_parts.append(mat_conf)
        confidence_components = {
            "color": round(color_conf, 4),
            "shape": round(shape_conf, 4),
            "size": round(size_conf, 4),
            "overall": round(float(np.mean(conf_parts)), 4),
        }
        if self.predict_material:
            confidence_components["material"] = round(mat_conf, 4)

        return AttributePrediction(
            id=obj_id,
            object_name=f"{size} {color} {shape}",
            shape=shape,
            color=color,
            material=material,
            size=size,
            confidence=confidence_components["overall"],
            confidence_components=confidence_components,
            shape_source=shape_out.get("shape_source", "dinov2"),
            shape_confidence=shape_conf,
            shape_probabilities=shape_out.get("shape_probabilities"),
            top2_margin=float(shape_out.get("top2_margin", 0.0)),
            color_prediction=color,
            color_confidence=color_conf,
            color_reliable=bool(color_out.get("color_reliable", False)),
            material_prediction=material,
            material_confidence=mat_conf,
            material_reliable=bool(mat_out.get("material_reliable", False)) if self.predict_material else False,
            classifier_shape=classifier_shape,
            size_prediction=size,
            size_confidence=size_conf,
        )

    def predict_batch(
        self,
        objects: List[dict],
        crops: Dict[str, np.ndarray],
        crop_masks: Optional[Dict[str, np.ndarray]] = None,
    ) -> List[AttributePrediction]:
        scene_areas = [
            max(0.0, (float(o["bbox"][2]) - float(o["bbox"][0])) *
                (float(o["bbox"][3]) - float(o["bbox"][1])))
            for o in objects if "bbox" in o
        ]
        crop_masks = crop_masks or {}
        predictions: List[AttributePrediction] = []
        for obj in objects:
            oid = obj["id"]
            crop = crops.get(oid)
            if crop is None:
                continue
            pred = self.predict_one(
                oid, crop, obj.get("bbox", [0, 0, 1, 1]), scene_areas,
                crop_mask=crop_masks.get(oid),
                mask_area=int(obj.get("mask_area", obj.get("area", 0))),
            )
            predictions.append(pred)
            logger.info(
                "  %s: %r shape=%s (%.2f) color=%s (%.2f)",
                oid, pred.object_name, pred.shape, pred.shape_confidence,
                pred.color, pred.color_confidence,
            )

        if self.debug_dir:
            save_shape_debug(self._shape_debug, self.debug_dir / "shape_debug.json")
            (self.debug_dir / "color_eval.json").write_text(
                json.dumps(self._color_eval, indent=2), encoding="utf-8",
            )
            if self.predict_material and self._material_eval:
                (self.debug_dir / "material_eval.json").write_text(
                    json.dumps(self._material_eval, indent=2), encoding="utf-8",
                )
        return predictions


GeometryAttributeClassifier = Dinov2AttributeClassifier
ClevrAttributeClassifier = Dinov2AttributeClassifier
