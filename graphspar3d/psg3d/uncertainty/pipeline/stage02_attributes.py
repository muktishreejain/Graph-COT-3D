"""Stage 02 — Geometry-based attribute extraction (no CLIP)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.musep.models.attribute_classifier import AttributePrediction, Dinov2AttributeClassifier

logger = logging.getLogger(__name__)


class Stage02Attributes:
    """CLEVR attributes from SAM masks + crops."""

    def __init__(
        self,
        dinov2_path: str = "checkpoints/dinov2_vitb14",
        shape_checkpoint: str | Path | None = None,
        color_checkpoint: str | Path | None = None,
        material_checkpoint: str | Path | None = None,
        device: str = "cuda",
        small_bbox_ratio: float = 0.65,
        debug_dir: Path | None = None,
        use_crop_hygiene: bool = True,
        crop_mode: str = "scene_bbox",
        color_reliable_threshold: float = 0.55,
        material_reliable_threshold: float = 0.55,
        predict_material: bool = False,
    ):
        self.use_crop_hygiene = use_crop_hygiene
        self.crop_mode = crop_mode
        self._classifier = Dinov2AttributeClassifier(
            dinov2_path=dinov2_path,
            shape_checkpoint=shape_checkpoint,
            color_checkpoint=color_checkpoint,
            material_checkpoint=material_checkpoint,
            device=device,
            small_bbox_ratio=small_bbox_ratio,
            debug_dir=debug_dir,
            color_reliable_threshold=color_reliable_threshold,
            material_reliable_threshold=material_reliable_threshold,
            predict_material=predict_material,
        )

    def run(
        self,
        out: OutputManager,
        image_path: Path,
        memory_tracker=None,
        *,
        skip_visualization: bool = False,
        runtime_profiler=None,
    ) -> List[AttributePrediction]:
        masks_json_path = out.masks_json
        masks_dir = out.masks_dir
        image_path = Path(image_path)

        with open(masks_json_path) as f:
            masks_payload = json.load(f)
        masks_data = masks_payload["masks"]
        img_h, img_w = masks_payload["image_size"]
        full_image = np.array(Image.open(image_path).convert("RGB"))

        crops: Dict[str, np.ndarray] = {}
        crop_masks: Dict[str, np.ndarray] = {}
        for m in masks_data:
            oid = m["id"]
            if self.use_crop_hygiene or self.crop_mode in ("scene_bbox", "mask_composite"):
                from graphspar3d.musep.perception.crop_hygiene import (
                    load_mask_bool,
                    prepare_scene_bbox_crop,
                    prepare_shape_classifier_crop,
                )

                mask_path = masks_dir / m.get("mask_path", f"masks/{oid}_mask.png")
                if mask_path.exists():
                    mask_full = load_mask_bool(mask_path, (img_h, img_w))
                    bbox = m.get("bbox", [0, 0, 1, 1])
                    if self.crop_mode == "mask_composite":
                        crop, metrics = prepare_shape_classifier_crop(
                            full_image, mask_full, bbox, image_size=(img_h, img_w),
                        )
                    else:
                        crop, metrics = prepare_scene_bbox_crop(
                            full_image, mask_full, bbox, image_size=(img_h, img_w),
                        )
                    crops[oid] = crop
                    x1, y1, x2, y2 = [int(v) for v in metrics["crop_box"]]
                    crop_masks[oid] = mask_full[y1:y2, x1:x2]
                    continue
            crop_path = masks_dir / m.get("crop_path", f"masks/crops/{oid}_crop.png")
            if not crop_path.exists():
                crop_path = masks_dir / "masks" / "crops" / f"{oid}_crop.png"
            if crop_path.exists():
                crops[oid] = np.array(Image.open(crop_path).convert("RGB"))

        from graphspar3d.utils.gpu_memory import log_memory, release_gpu_memory

        if memory_tracker is not None:
            memory_tracker.before_load("DINOv2")
        else:
            log_memory("before_load_DINOv2")
        if runtime_profiler is not None:
            runtime_profiler.start("dinov2_load")
        self._classifier.load_model()
        if runtime_profiler is not None:
            runtime_profiler.end("dinov2_load")
        if memory_tracker is not None:
            memory_tracker.after_load("DINOv2")
        else:
            log_memory("after_load_DINOv2")

        if runtime_profiler is not None:
            runtime_profiler.start("attribute_inference")
        predictions = self._classifier.predict_batch(masks_data, crops, crop_masks=crop_masks)
        if runtime_profiler is not None:
            runtime_profiler.end("attribute_inference", num_objects=len(predictions))
        crops.clear()
        crop_masks.clear()
        del full_image

        from graphspar3d.utils.object_identity import disambiguate_object_names, validate_identity_chain
        attr_dicts = [p.to_dict() for p in predictions]
        validate_identity_chain([], masks_data, attr_dicts)
        attr_dicts = disambiguate_object_names(attr_dicts)
        by_id = {a["id"]: a for a in attr_dicts}
        for p in predictions:
            if p.id in by_id:
                p.object_name = by_id[p.id]["object_name"]

        payload = {
            "image_path": str(image_path),
            "objects": [p.to_dict() for p in predictions],
            "num_objects": len(predictions),
            "backend": "dinov2",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        out.write_json(payload, out.attributes_json)
        if not skip_visualization:
            self._visualize(predictions, image_path, masks_data, out.attribute_overlay_png)
        self._classifier.unload_model()
        if memory_tracker is not None:
            memory_tracker.after_unload("DINOv2")
        else:
            release_gpu_memory("after_unload_DINOv2")
        return predictions

    def _visualize(
        self,
        predictions: List[AttributePrediction],
        image_path: Path,
        masks_data: List[dict],
        overlay_path: Path,
    ) -> None:
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 16)
        except OSError:
            font = ImageFont.load_default()
        bbox_by_id = {m["id"]: m["bbox"] for m in masks_data}
        for pred in predictions:
            bbox = bbox_by_id.get(pred.id)
            if not bbox:
                continue
            cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
            text = pred.object_name
            tb = draw.textbbox((cx, cy), text, font=font, anchor="mm")
            pad = 3
            draw.rectangle([tb[0] - pad, tb[1] - pad, tb[2] + pad, tb[3] + pad], fill=(0, 0, 0))
            draw.text((cx, cy), text, fill=(255, 255, 255), font=font, anchor="mm")
        overlay_path = Path(overlay_path)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(overlay_path)

    @staticmethod
    def load_from_json(json_path: Path) -> dict:
        with open(json_path) as f:
            return json.load(f)

    @staticmethod
    def attributes_by_id(data: dict) -> Dict[str, dict]:
        return {o["id"]: o for o in data.get("objects", [])}
