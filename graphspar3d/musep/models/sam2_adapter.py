"""
SAM 2.1 Adapter — Stage 2 (Segmentation)
==========================================
Primary backend:  pip install sam-2  →  SAM2ImagePredictor (native API)
Fallback backend: HuggingFace transformers mask-generation pipeline

For each detected bounding box from Stage 1, this adapter:
    1. Feeds the box prompt to SAM 2.1.
    2. Returns the best binary mask (multimask_output=False).
    3. Saves the mask as a grayscale PNG and the masked crop as an RGB PNG.

Output contract per object:
    id:          str   — matches detection id
    label:       str
    confidence:  float — SAM score
    bbox:        list  — [x1, y1, x2, y2]
    area:        int   — mask area in pixels
    mask_path:   str   — relative path to grayscale mask PNG
    crop_path:   str   — relative path to RGB crop PNG
    sam_score:   float
"""

from __future__ import annotations

import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ── Mask result dataclass ─────────────────────────────────────────────────────

@dataclass
class MaskResult:
    id: str
    label: str
    confidence: float
    bbox: List[float]
    area: int
    mask: np.ndarray   # (H, W) bool
    sam_score: float
    mask_path: str = ""
    crop_path: str = ""
    florence_label: str = ""

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "label": self.label,
            "bbox": [round(float(v), 2) for v in self.bbox],
            "area": int(self.area),
            "mask_path": self.mask_path,
            "crop_path": self.crop_path,
            "sam_score": round(float(self.sam_score), 4),
        }
        if self.florence_label:
            d["florence_label"] = self.florence_label
        if self.confidence >= 0:
            d["confidence"] = round(float(self.confidence), 4)
        return d


# ── Adapter ───────────────────────────────────────────────────────────────────

class Sam2Adapter:
    """
    Wraps SAM 2.1 and exposes the standard pipeline API.
    """

    def __init__(
        self,
        variant: str = "hiera_small",
        hf_model_id: str = "facebook/sam2.1-hiera-small",
        checkpoint: Optional[str] = None,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
        min_mask_area: int = 200,
        bbox_expand_retry: Optional[List[float]] = None,
        prefer_hf: bool = True,
        device: str = "cuda",
    ):
        self.variant = variant
        self.hf_model_id = hf_model_id
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self.min_mask_area = min_mask_area
        self.bbox_expand_retry = list(bbox_expand_retry or (0.05, 0.10))
        self.prefer_hf = prefer_hf
        self.device = device

        self._predictor = None
        self._hf_processor = None
        self._hf_model = None
        self._backend: Optional[str] = None

    # ── public API ────────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load SAM 2.1 with configurable backend priority."""
        logger.info("[Stage 2] Loading SAM 2.1 (%s) …", self.variant)

        if self.prefer_hf:
            primary = ("hf", self._load_hf)
            secondary = ("native", self._load_native_pip)
        else:
            primary = ("native", self._load_native_pip)
            secondary = ("hf", self._load_hf)

        try:
            primary[1]()
            logger.info("  ✓ SAM 2.1 loaded via %s backend", self._backend)
            return
        except Exception as primary_exc:
            logger.warning(
                "  Primary backend '%s' failed: %s — trying '%s' …",
                primary[0], primary_exc, secondary[0]
            )

        try:
            secondary[1]()
            logger.info("  ✓ SAM 2.1 loaded via %s backend", self._backend)
            return
        except Exception as secondary_exc:
            raise RuntimeError(
                "SAM 2.1 could not be loaded.\n"
                f"  Tried primary backend: {primary[0]}\n"
                f"  Tried secondary backend: {secondary[0]}\n"
                f"  Last error: {secondary_exc}\n"
                "  Fix options:\n"
                "    1) pip install transformers>=4.49\n"
                "    2) pip install sam-2\n"
                "    3) verify model id and internet access"
            ) from secondary_exc

    def run_inference(
        self,
        image: Image.Image,
        detections: List[dict],
    ) -> List[MaskResult]:
        """
        Segment each detected object using its bounding box as a prompt.

        Args:
            image:      PIL RGB image (original resolution).
            detections: List of detection dicts from Stage 1 (each has id, label, confidence, bbox).

        Returns:
            List of MaskResult (one per detection that produces a valid mask).
        """
        if self._predictor is None:
            raise RuntimeError("Call load_model() before run_inference().")

        img_np = np.array(image.convert("RGB"))

        if self._backend == "native_pip":
            self._predictor.set_image(img_np)
        # HF backend processes per-box; set_image not applicable

        results: List[MaskResult] = []
        for det in detections:
            bbox = det["bbox"]
            obj_id = det["id"]
            label = det.get("label", "object")
            florence_label = det.get("florence_label", "")
            det_confidence = det.get("confidence", -1.0)

            mask, sam_score = self._predict_mask(img_np, bbox)
            if mask is None:
                logger.warning("  No valid mask for %s (label=%s) — skipped", obj_id, label)
                continue

            area = int(mask.sum())
            if area < self.min_mask_area:
                logger.warning(
                    "  Mask for %s too small (%d px < %d) — skipped",
                    obj_id, area, self.min_mask_area
                )
                continue

            results.append(MaskResult(
                id=obj_id,
                label=label,
                confidence=float(det_confidence) if det_confidence is not None else -1.0,
                bbox=bbox,
                area=area,
                mask=mask,
                sam_score=float(sam_score),
                florence_label=florence_label,
            ))

        if detections and len(results) == 0:
            raise RuntimeError(
                "SAM 2.1 produced zero valid masks for all detections.\n"
                f"  backend={self._backend}, min_mask_area={self.min_mask_area}, "
                f"num_detections={len(detections)}"
            )

        logger.info("  Generated %d valid masks from %d detections", len(results), len(detections))
        return results

    def save_outputs(
        self,
        results: List[MaskResult],
        image: Image.Image,
        output_dir: Path,
        image_path: str,
    ) -> Path:
        """
        Save masks.json + masks/<id>_mask.png + masks/crops/<id>_crop.png.

        Returns:
            Path to masks.json.
        """
        output_dir = Path(output_dir)
        masks_dir = output_dir / "masks"
        crops_dir = output_dir / "masks" / "crops"
        masks_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)

        img_rgb = np.array(image.convert("RGB"))

        for res in results:
            mask_fname = f"{res.id}_mask.png"
            crop_fname = f"{res.id}_crop.png"
            mask_abs = masks_dir / mask_fname
            crop_abs = crops_dir / crop_fname

            # Binary mask PNG (grayscale)
            mask_img = Image.fromarray((res.mask * 255).astype(np.uint8), mode="L")
            mask_img.save(mask_abs)

            # RGB crop: image pixels inside the bounding box, background zeroed
            x1, y1, x2, y2 = [int(round(v)) for v in res.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.width, x2), min(image.height, y2)
            crop = img_rgb[y1:y2, x1:x2].copy()
            crop_mask = res.mask[y1:y2, x1:x2]
            crop[~crop_mask] = 0
            Image.fromarray(crop).save(crop_abs)

            res.mask_path = str(Path("masks") / mask_fname)
            res.crop_path = str(Path("masks") / "crops" / crop_fname)

        payload = {
            "image_path": str(image_path),
            "image_size": [image.height, image.width],
            "masks": [r.to_dict() for r in results],
            "num_masks": len(results),
            "model": self.hf_model_id if str(self._backend).startswith("hf") else f"sam2.1-{self.variant}",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        json_path = output_dir / "masks.json"
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("  Saved → %s (%d masks)", json_path, len(results))
        return json_path

    def visualize(
        self,
        image: Image.Image,
        results: List[MaskResult],
        output_dir: Path,
        canonical_labels: Optional[Dict[str, str]] = None,
        output_path: Optional[Path] = None,
    ) -> Path:
        """Overlay coloured masks on the image and save mask overlay PNG."""
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        _CLEVR_RGB = {
            "red": (1.0, 0.27, 0.27), "green": (0.27, 0.67, 0.27), "blue": (0.27, 0.4, 1.0),
            "yellow": (1.0, 0.93, 0.13), "purple": (0.73, 0.27, 1.0), "cyan": (0.13, 0.93, 1.0),
            "brown": (0.67, 0.4, 0.13), "gray": (0.67, 0.67, 0.67),
        }

        img_np = np.array(image.convert("RGB"))
        overlay = img_np.copy().astype(float)
        legend_patches = []

        for i, res in enumerate(results):
            display = (canonical_labels or {}).get(res.id, res.label)
            # Parse CLEVR color from canonical name if available
            color_key = "gray"
            for c in _CLEVR_RGB:
                if c in display.lower():
                    color_key = c
                    break
            color = np.array(_CLEVR_RGB.get(color_key, plt.get_cmap("tab10")(i % 10)[:3])) * 255
            mask_bool = res.mask.astype(bool)
            for ch in range(3):
                channel = overlay[:, :, ch]
                channel[mask_bool] = channel[mask_bool] * 0.4 + color[ch] * 0.6
                overlay[:, :, ch] = channel
            legend_patches.append(
                mpatches.Patch(color=color / 255, label=f"{res.id}: {display}")
            )

        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.imshow(overlay.astype(np.uint8))
        ax.axis("off")
        if legend_patches:
            ax.legend(handles=legend_patches, loc="upper right", fontsize=8)
        ax.set_title("SAM 2.1 Segmentation Masks", fontsize=14)
        plt.tight_layout()

        out_path = Path(output_path) if output_path else output_dir / "mask_overlay.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Visualization → %s", out_path)
        return out_path

    def unload_model(self) -> None:
        """Release GPU memory."""
        import torch
        self._predictor = None
        self._hf_processor = None
        self._hf_model = None
        torch.cuda.empty_cache()
        logger.info("[Stage 2] SAM 2.1 unloaded — CUDA cache cleared.")

    # ── Native pip backend ────────────────────────────────────────────────────

    def _load_native_pip(self) -> None:
        """Load SAM 2.1 via the official `pip install sam-2` package."""
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if not self.checkpoint or not Path(self.checkpoint).exists():
            raise FileNotFoundError(
                f"SAM 2.1 checkpoint not found: {self.checkpoint}\n"
                f"Download with: python tools/setup/download_checkpoints.py"
            )

        sam2_model = build_sam2(
            config_file=self.model_cfg,
            ckpt_path=self.checkpoint,
            device=self.device,
        )
        self._predictor = SAM2ImagePredictor(sam2_model)
        self._backend = "native_pip"

    def _load_hf(self) -> None:
        """
        Load SAM 2.1 via HuggingFace.

        Priority:
          1) Sam2Processor + Sam2Model (box-prompted segmentation, preferred)
          2) mask-generation pipeline (crop-based fallback)
        """
        import torch
        try:
            from transformers import Sam2Model, Sam2Processor

            self._hf_processor = Sam2Processor.from_pretrained(
                self.hf_model_id, local_files_only=True,
            )
            dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self._hf_model = Sam2Model.from_pretrained(
                self.hf_model_id,
                dtype=dtype,
                local_files_only=True,
            )
            self._hf_model = self._hf_model.to(self.device).eval()
            self._predictor = (self._hf_processor, self._hf_model)
            self._backend = "hf_model"
            return
        except Exception as model_exc:
            logger.warning(
                "  HF Sam2Model API failed (%s); falling back to HF mask-generation pipeline.",
                model_exc,
            )

        from transformers import pipeline as hf_pipeline

        self._predictor = hf_pipeline(
            "mask-generation",
            model=self.hf_model_id,
            device=0 if self.device.startswith("cuda") else -1,
            torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32,
        )
        self._backend = "hf_pipeline"

    def _predict_mask(
        self,
        img_np: np.ndarray,
        bbox: List[float],
    ) -> Tuple[Optional[np.ndarray], float]:
        """
        Run box-prompted prediction for a single object.

        Returns:
            (binary_mask [H, W] bool, sam_score float) or (None, 0.0) on failure.
        """
        H, W = img_np.shape[:2]
        x1, y1, x2, y2 = bbox
        x1 = max(0.0, x1); y1 = max(0.0, y1)
        x2 = min(float(W), x2); y2 = min(float(H), y2)

        if (x2 - x1) < 2 or (y2 - y1) < 2:
            return None, 0.0

        retry_margins = [0.0, *self.bbox_expand_retry]
        last_exc: Optional[Exception] = None
        for margin in retry_margins:
            trial_box = self._expand_bbox(bbox, margin, W, H)
            try:
                if self._backend == "native_pip":
                    return self._predict_native(np.array(trial_box))
                if self._backend == "hf_model":
                    return self._predict_hf_model(img_np, trial_box)
                return self._predict_hf_pipeline(img_np, trial_box)
            except Exception as exc:
                last_exc = exc
                continue

        logger.warning("  SAM2 predict failed for bbox %s: %s", bbox, last_exc)
        return None, 0.0

    @staticmethod
    def _expand_bbox(
        bbox: List[float],
        margin_frac: float,
        width: int,
        height: int,
    ) -> List[float]:
        """Expand a box by a fraction of its size, clamped to image bounds."""
        if margin_frac <= 0.0:
            return [float(v) for v in bbox]

        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)
        pad_x = box_w * margin_frac
        pad_y = box_h * margin_frac
        return [
            max(0.0, x1 - pad_x),
            max(0.0, y1 - pad_y),
            min(float(width), x2 + pad_x),
            min(float(height), y2 + pad_y),
        ]

    def _predict_native(self, box_xyxy: np.ndarray) -> Tuple[np.ndarray, float]:
        masks, scores, _ = self._predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box_xyxy,
            multimask_output=False,
        )
        best_mask = masks[0].astype(bool)
        best_score = float(scores[0])
        return best_mask, best_score

    def _predict_hf_model(
        self,
        img_np: np.ndarray,
        bbox: List[float],
    ) -> Tuple[np.ndarray, float]:
        """
        Box-prompted HF Sam2Model path.
        """
        import torch

        x1, y1, x2, y2 = [float(v) for v in bbox]
        image = Image.fromarray(img_np)

        # One image, one box prompt -> shape [B=1, N=1, 4]
        inputs = self._hf_processor(
            images=image,
            input_boxes=[[[x1, y1, x2, y2]]],
            return_tensors="pt",
        )
        model_dtype = next(self._hf_model.parameters()).dtype
        prepared: dict = {}
        for key, value in inputs.items():
            if not hasattr(value, "to"):
                prepared[key] = value
                continue
            if value.is_floating_point():
                prepared[key] = value.to(device=self.device, dtype=model_dtype)
            else:
                prepared[key] = value.to(self.device)
        inputs = prepared

        with torch.no_grad():
            outputs = self._hf_model(**inputs)

        post_process = getattr(self._hf_processor, "post_process_masks", None)
        if post_process is None and hasattr(self._hf_processor, "image_processor"):
            post_process = getattr(self._hf_processor.image_processor, "post_process_masks", None)
        if post_process is None:
            raise RuntimeError("Sam2Processor does not expose post_process_masks.")

        processed_masks = post_process(
            outputs.pred_masks.detach().cpu(),
            inputs["original_sizes"].detach().cpu(),
        )

        masks_obj = processed_masks[0]
        if isinstance(masks_obj, list):
            if len(masks_obj) == 0:
                raise RuntimeError("HF SAM returned empty mask list.")
            masks_obj = masks_obj[0]
        if hasattr(masks_obj, "detach"):
            masks_np = masks_obj.detach().cpu().numpy()
        else:
            masks_np = np.asarray(masks_obj)
        if masks_np.ndim == 4:
            masks_np = masks_np[0]
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]
        if masks_np.ndim != 3:
            raise RuntimeError(f"Unexpected HF SAM mask shape: {masks_np.shape}")

        iou_scores = outputs.iou_scores.detach().float().cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(iou_scores)) if iou_scores.size > 0 else 0
        best_idx = min(best_idx, masks_np.shape[0] - 1)
        best_mask = masks_np[best_idx] > 0
        best_score = float(iou_scores[best_idx]) if iou_scores.size > 0 else 1.0
        return best_mask, best_score

    def _predict_hf_pipeline(
        self,
        img_np: np.ndarray,
        bbox: List[float],
    ) -> Tuple[np.ndarray, float]:
        """
        HF pipeline mask-generation does not support box prompts directly.
        We crop the image to the bbox, run mask generation, then paste back.
        """
        H, W = img_np.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        crop = Image.fromarray(img_np[y1:y2, x1:x2])

        outputs = self._predictor(crop, points_per_batch=1)
        if isinstance(outputs, dict):
            outputs = [outputs]

        if not outputs:
            return None, 0.0

        candidate_masks: List[np.ndarray] = []
        candidate_scores: List[float] = []

        for out in outputs:
            if isinstance(out, dict) and "masks" in out:
                masks_blob = out["masks"]
                if isinstance(masks_blob, list):
                    for m in masks_blob:
                        if isinstance(m, dict) and "mask" in m:
                            candidate_masks.append(np.array(m["mask"]).astype(bool))
                            candidate_scores.append(float(m.get("score", out.get("score", 1.0))))
                        else:
                            candidate_masks.append(np.array(m).astype(bool))
                            candidate_scores.append(float(out.get("score", 1.0)))
                else:
                    candidate_masks.append(np.array(masks_blob).astype(bool))
                    candidate_scores.append(float(out.get("score", 1.0)))
            elif isinstance(out, dict) and "mask" in out:
                candidate_masks.append(np.array(out["mask"]).astype(bool))
                candidate_scores.append(float(out.get("score", 1.0)))

        if not candidate_masks:
            return None, 0.0

        best_idx = int(np.argmax(np.array(candidate_scores)))
        crop_mask = candidate_masks[best_idx]
        score = candidate_scores[best_idx]

        # Paste crop mask back into full-image mask
        full_mask = np.zeros((H, W), dtype=bool)
        if crop_mask.shape != (y2 - y1, x2 - x1):
            crop_mask = np.array(
                Image.fromarray(crop_mask.astype(np.uint8) * 255, mode="L").resize(
                    (x2 - x1, y2 - y1), resample=Image.NEAREST
                )
            ) > 127
        full_mask[y1:y2, x1:x2] = crop_mask
        return full_mask, score
