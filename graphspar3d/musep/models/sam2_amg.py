"""
SAM 2.1 Automatic Mask Generation — Stage 1 object discovery.

No detector or text prompts. SAM proposes all object masks on the full image.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class AmgMask:
    id: str
    mask: np.ndarray
    bbox: List[float]
    mask_area: int
    sam_score: float
    mask_path: str = ""
    crop_path: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "mask_area": int(self.mask_area),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "area": int(self.mask_area),
            "mask_path": self.mask_path,
            "crop_path": self.crop_path,
            "sam_score": round(float(self.sam_score), 4),
            "label": "object",
        }


@dataclass
class _MaskRecord:
    mask: np.ndarray
    bbox: List[float]
    area: int
    predicted_iou: float
    stability_score: float

    @property
    def quality(self) -> float:
        return float(self.predicted_iou * self.stability_score)


class Sam2AmgDiscovery:
    """SAM 2.1 automatic mask generation for CLEVR-style scenes."""

    def __init__(
        self,
        checkpoint: str,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
        device: str = "cuda",
        points_per_side: int = 32,
        pred_iou_thresh: float = 0.90,
        stability_score_thresh: float = 0.95,
        box_nms_thresh: float = 0.7,
        min_area_frac: float = 0.0010,
        tau_contain: float = 0.80,
        tau_iou: float = 0.85,
        tau_iou_small: float = 0.60,
        small_mask_area_frac: float = 0.006,
        tau_contain_small: float = 0.50,
        centroid_dup_dist_frac: float = 0.04,
        highlight_v_min: float = 0.82,
        highlight_area_frac: float = 0.012,
        bbox_dup_iou: float = 0.50,
        bbox_dup_area_ratio: float = 0.85,
        tau_bbox_iou: float = 0.65,
        s_thresh: float = 0.15,
        v_margin: float = 0.12,
        shadow_chromatic_min: float = 0.18,
        shadow_dark_value_max: float = 0.22,
        solidity_thresh: float = 0.85,
        bg_area_frac: float = 0.40,
        bg_border_frac: float = 0.30,
        # Legacy alias — overridden by min_area_frac when building records.
        min_mask_area: int = 0,
        # Multi-object mask splitting (under-segmentation recovery).
        split_min_component_frac: float = 0.10,
        split_min_component_pixels: int = 80,
        split_color_delta_e: float = 14.0,
        split_depth_rel_sep: float = 0.06,
        split_enable_color: bool = True,
        split_enable_cc: bool = True,
        split_enable_depth: bool = True,
        # Depth-split guards (defaults overridden by configs/clevr.yaml depth_split).
        depth_split_min_gap: float = 0.15,
        depth_split_min_gap_abs: float = 0.02,
        min_fragment_area: int = 120,
        min_fragment_area_frac: float = 0.12,
        compactness_min: float = 0.35,
        merge_overlap_min: float = 0.92,
        sibling_overlap_merge_min: float = 0.02,
        # Small-object second pass (configs/clevr.yaml small_object)
        second_pass_enabled: bool = True,
        small_object_area_floor: int = 120,
        second_pass_iou_max: float = 0.35,
        second_pass_containment_max: float = 0.45,
        second_pass_chromatic_min: float = 0.20,
        shadow_preserve_compactness_min: float = 0.55,
        # Multi-scale SAM2 for small-object recovery
        multiscale_enabled: bool = True,
        multiscale_scale: float = 2.0,
        multiscale_grid: int = 4,
        multiscale_sparse_ratio: float = 0.45,
        # CLEVR foreground CC proposals
        cc_proposals_enabled: bool = True,
        cc_min_saturation: int = 45,
        cc_min_area_frac: float = 0.00035,
        # Coverage-triggered recovery from rejected mask pool
        coverage_recovery_enabled: bool = True,
        coverage_min_ratio: float = 0.55,
        coverage_recovery_iou_max: float = 0.30,
        # Depth-variance gap recovery (after VGGT point map)
        depth_variance_pass_enabled: bool = True,
        depth_std_grid: int = 8,
        depth_std_thresh: float = 0.035,
        depth_gap_coverage_max: float = 0.30,
        depth_gap_recovery_iou_max: float = 0.35,
        # Occlusion-proxy recovery from rejected SAM pool
        occlusion_proxy_pass_enabled: bool = True,
        occlusion_proxy_iou_min: float = 0.15,
        occlusion_proxy_iou_max: float = 0.55,
    ):
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self.device = device
        self.points_per_side = points_per_side
        self.pred_iou_thresh = pred_iou_thresh
        self.stability_score_thresh = stability_score_thresh
        self.box_nms_thresh = box_nms_thresh
        self.min_area_frac = min_area_frac
        self.tau_contain = tau_contain
        self.tau_iou = tau_iou
        self.tau_iou_small = tau_iou_small
        self.small_mask_area_frac = small_mask_area_frac
        self.tau_contain_small = tau_contain_small
        self.centroid_dup_dist_frac = centroid_dup_dist_frac
        self.highlight_v_min = highlight_v_min
        self.highlight_area_frac = highlight_area_frac
        self.bbox_dup_iou = bbox_dup_iou
        self.bbox_dup_area_ratio = bbox_dup_area_ratio
        self.tau_bbox_iou = tau_bbox_iou
        self.s_thresh = s_thresh
        self.v_margin = v_margin
        self.shadow_chromatic_min = shadow_chromatic_min
        self.shadow_dark_value_max = shadow_dark_value_max
        self.solidity_thresh = solidity_thresh
        self.bg_area_frac = bg_area_frac
        self.bg_border_frac = bg_border_frac
        self.min_mask_area = min_mask_area
        self.split_min_component_frac = split_min_component_frac
        self.split_min_component_pixels = split_min_component_pixels
        self.split_color_delta_e = split_color_delta_e
        self.split_depth_rel_sep = split_depth_rel_sep
        self.split_enable_color = split_enable_color
        self.split_enable_cc = split_enable_cc
        self.split_enable_depth = split_enable_depth
        self.depth_split_min_gap = depth_split_min_gap
        self.depth_split_min_gap_abs = depth_split_min_gap_abs
        self.min_fragment_area = min_fragment_area
        self.min_fragment_area_frac = min_fragment_area_frac
        self.compactness_min = compactness_min
        self.merge_overlap_min = merge_overlap_min
        self.sibling_overlap_merge_min = sibling_overlap_merge_min
        self.second_pass_enabled = second_pass_enabled
        self.small_object_area_floor = small_object_area_floor
        self.second_pass_iou_max = second_pass_iou_max
        self.second_pass_containment_max = second_pass_containment_max
        self.second_pass_chromatic_min = second_pass_chromatic_min
        self.shadow_preserve_compactness_min = shadow_preserve_compactness_min
        self.multiscale_enabled = multiscale_enabled
        self.multiscale_scale = multiscale_scale
        self.multiscale_grid = multiscale_grid
        self.multiscale_sparse_ratio = multiscale_sparse_ratio
        self.cc_proposals_enabled = cc_proposals_enabled
        self.cc_min_saturation = cc_min_saturation
        self.cc_min_area_frac = cc_min_area_frac
        self.coverage_recovery_enabled = coverage_recovery_enabled
        self.coverage_min_ratio = coverage_min_ratio
        self.coverage_recovery_iou_max = coverage_recovery_iou_max
        self.depth_variance_pass_enabled = depth_variance_pass_enabled
        self.depth_std_grid = depth_std_grid
        self.depth_std_thresh = depth_std_thresh
        self.depth_gap_coverage_max = depth_gap_coverage_max
        self.depth_gap_recovery_iou_max = depth_gap_recovery_iou_max
        self.occlusion_proxy_pass_enabled = occlusion_proxy_pass_enabled
        self.occlusion_proxy_iou_min = occlusion_proxy_iou_min
        self.occlusion_proxy_iou_max = occlusion_proxy_iou_max
        self._generator = None
        self.last_depth_split_report: dict = {}
        self.last_small_object_report: dict = {}
        self.last_coverage_report: dict = {}
        self.last_depth_gap_report: dict = {}

    def load_model(self) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_load, record_model_load_complete
        t0 = record_model_load("SAM2")
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        if not Path(self.checkpoint).exists():
            raise FileNotFoundError(f"SAM2 checkpoint not found: {self.checkpoint}")

        sam2_model = build_sam2(
            config_file=self.model_cfg,
            ckpt_path=self.checkpoint,
            device=self.device,
        )
        # Do not rely on SAM2's min_mask_region_area post-process (_C extension often missing).
        self._generator = SAM2AutomaticMaskGenerator(
            sam2_model,
            points_per_side=self.points_per_side,
            pred_iou_thresh=self.pred_iou_thresh,
            stability_score_thresh=self.stability_score_thresh,
            box_nms_thresh=self.box_nms_thresh,
            min_mask_region_area=0,
        )
        logger.info(
            "[Stage 1] SAM2 AMG loaded (points_per_side=%d, pred_iou=%.2f, stability=%.2f)",
            self.points_per_side,
            self.pred_iou_thresh,
            self.stability_score_thresh,
        )
        record_model_load_complete("SAM2", t0)

    def unload_model(self) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_unload
        record_model_unload("SAM2")
        self._generator = None
        from graphspar3d.utils.gpu_memory import release_gpu_memory

        release_gpu_memory("SAM2 AMG unload")
        logger.info("[Stage 1] SAM2 AMG unloaded — CUDA cache cleared.")

    def discover(self, image: Image.Image) -> List[AmgMask]:
        if self._generator is None:
            raise RuntimeError("Call load_model() before discover().")

        img_rgb = np.array(image.convert("RGB"))
        H, W = img_rgb.shape[:2]
        image_area = H * W

        raw = self._generator.generate(img_rgb)
        logger.info("[Stage 1] AMG produced %d raw masks", len(raw))

        records: List[_MaskRecord] = []
        raw_pool: List[_MaskRecord] = []
        rejected_by_area: List[_MaskRecord] = []
        min_pixels = max(int(self.min_area_frac * image_area), self.min_mask_area, 1)
        small_floor = max(int(self.small_object_area_floor), 1)
        for ann in raw:
            mask = ann["segmentation"].astype(bool)
            area = int(mask.sum())
            if area == 0:
                continue
            bbox = _mask_to_bbox(mask, ann.get("bbox"))
            if bbox is None:
                continue
            pred_iou = float(ann.get("predicted_iou", 0.9))
            stability = float(ann.get("stability_score", pred_iou))
            rec = _MaskRecord(mask, bbox, area, pred_iou, stability)
            if area >= small_floor:
                raw_pool.append(rec)
            if area >= min_pixels:
                records.append(rec)
            elif area >= small_floor:
                rejected_by_area.append(rec)

        records = self._filter_masks(records, img_rgb, H, W, image_area)
        records = self._split_merged_masks(records, img_rgb, H, W, image_area)

        ms_report: dict = {"enabled": self.multiscale_enabled, "added": 0}
        if self.multiscale_enabled:
            records, ms_report = self._multiscale_recovery(
                records, img_rgb, H, W, image_area,
            )

        cc_report: dict = {"enabled": self.cc_proposals_enabled, "added": 0}
        if self.cc_proposals_enabled:
            records, cc_report = self._add_cc_proposals(
                records, img_rgb, H, W, image_area,
            )

        if self.second_pass_enabled and raw_pool:
            records, small_report = self._second_pass_small_recovery(
                records, raw_pool, img_rgb, H, W, image_area,
            )
            self.last_small_object_report = {**small_report, "multiscale": ms_report, "cc_proposals": cc_report}
        else:
            self.last_small_object_report = {
                "second_pass_enabled": self.second_pass_enabled,
                "candidates": len(raw_pool),
                "recovered": 0,
                "rejected_overlap": 0,
                "rejected_shadow": 0,
                "final_count": len(records),
                "multiscale": ms_report,
                "cc_proposals": cc_report,
            }

        cov_report: dict = {"enabled": self.coverage_recovery_enabled, "recovered": 0}
        if self.coverage_recovery_enabled:
            kept_ids = {id(r) for r in records}
            rejected_all = list(rejected_by_area)
            for r in raw_pool:
                if id(r) not in kept_ids and r.area >= small_floor:
                    rejected_all.append(r)
            records, cov_report = self._coverage_recovery(
                records, rejected_all, img_rgb, H, W, image_area,
            )
        self.last_coverage_report = cov_report
        self.last_small_object_report["coverage_recovery"] = cov_report

        occ_report: dict = {"enabled": self.occlusion_proxy_pass_enabled, "recovered": 0}
        if self.occlusion_proxy_pass_enabled and raw_pool:
            kept_ids = {id(r) for r in records}
            rejected_pool = [
                r for r in raw_pool
                if id(r) not in kept_ids and r.area >= small_floor
            ]
            records, occ_report = self._occlusion_proxy_recovery(
                records, rejected_pool, img_rgb, H, W, image_area,
            )
        self.last_small_object_report["occlusion_proxy"] = occ_report

        records.sort(key=lambda r: r.area, reverse=True)

        results: List[AmgMask] = []
        for i, rec in enumerate(records):
            results.append(AmgMask(
                id=f"obj_{i:02d}",
                mask=rec.mask,
                bbox=rec.bbox,
                mask_area=rec.area,
                sam_score=rec.quality,
            ))

        logger.info("[Stage 1] Kept %d object masks after filtering", len(results))
        if not results:
            raise RuntimeError("SAM2 AMG produced zero valid object masks.")
        return results

    def refine_masks_with_pointmap(
        self,
        masks: List[AmgMask],
        image: Image.Image,
        point_map: np.ndarray,
    ) -> List[AmgMask]:
        """Optional depth-cluster split when VGGT point map is available (pre-attributes)."""
        from graphspar3d.musep.perception.depth_split_tracker import DepthSplitTracker

        if not self.split_enable_depth or not masks:
            self.last_depth_split_report = {"skipped": True, "reason": "depth_split_disabled"}
            return masks

        tracker = DepthSplitTracker()
        tracker.finalize(len(masks), len(masks))

        img_rgb = np.array(image.convert("RGB"))
        H, W = img_rgb.shape[:2]
        image_area = H * W
        min_pixels = max(int(self.split_min_component_pixels), 1)

        records = [
            _MaskRecord(m.mask, m.bbox, m.mask_area, m.sam_score, m.sam_score)
            for m in masks
        ]
        refined: List[_MaskRecord] = []
        for idx, rec in enumerate(records):
            parts = _depth_cluster_split_mask(
                rec.mask,
                point_map,
                (H, W),
                min_pixels=min_pixels,
                min_frac=self.split_min_component_frac,
                rel_z_sep=self.split_depth_rel_sep,
                min_gap_rel=self.depth_split_min_gap,
                min_gap_abs=self.depth_split_min_gap_abs,
            )
            if not parts or len(parts) < 2:
                refined.append(rec)
                continue

            tracker.record_attempt(idx, rec.area, len(parts))

            if not _validate_depth_split(
                parts,
                rec.mask,
                img_rgb,
                image_area,
                self.split_min_component_frac,
                min_fragment_area=self.min_fragment_area,
                min_fragment_area_frac=self.min_fragment_area_frac,
                compactness_min=self.compactness_min,
                min_gap_rel=self.depth_split_min_gap,
                min_gap_abs=self.depth_split_min_gap_abs,
                point_map=point_map,
                image_size=(H, W),
            ):
                tracker.record_rejected(idx, rec.area, "validation_failed")
                refined.append(rec)
                continue

            if _depth_split_should_merge(
                parts,
                rec.mask,
                merge_overlap_min=self.merge_overlap_min,
                sibling_overlap_merge_min=self.sibling_overlap_merge_min,
            ):
                tracker.record_merged_back(idx, rec.area)
                refined.append(rec)
                continue

            tracker.record_accepted(idx, rec.area, [int(p.sum()) for p in parts])
            for sub in parts:
                refined.append(_record_from_submask(sub, rec))

        n_accepted = tracker.accepted_splits
        if n_accepted == 0:
            self.last_depth_split_report = tracker.to_dict()
            if not self.depth_variance_pass_enabled:
                self.last_depth_gap_report = {"enabled": False}
                return masks
            records = [
                _MaskRecord(m.mask, m.bbox, m.mask_area, m.sam_score, m.sam_score)
                for m in masks
            ]
            records, gap_report = self._depth_gap_cc_recovery(
                records, img_rgb, point_map, H, W, image_area,
            )
            self.last_depth_gap_report = gap_report
            if len(records) == len(masks):
                return masks
            return [
                AmgMask(
                    id=f"obj_{i:02d}",
                    mask=r.mask,
                    bbox=r.bbox,
                    mask_area=r.area,
                    sam_score=r.quality,
                )
                for i, r in enumerate(records)
            ]

        refined = self._filter_post_split(refined, img_rgb, H, W, image_area)
        refined.sort(key=lambda r: r.area, reverse=True)
        logger.info(
            "[split] depth: %d accepted splits → %d records (attempted=%d rejected=%d merged_back=%d)",
            n_accepted, len(refined),
            tracker.attempted_splits, tracker.rejected_splits, tracker.merged_back,
        )
        tracker.finalize(len(masks), len(refined))
        self.last_depth_split_report = tracker.to_dict()
        result_records = refined
        if self.depth_variance_pass_enabled:
            result_records, gap_report = self._depth_gap_cc_recovery(
                result_records, img_rgb, point_map, H, W, image_area,
            )
            self.last_depth_gap_report = gap_report
        else:
            self.last_depth_gap_report = {"enabled": False}
        return [
            AmgMask(
                id=f"obj_{i:02d}",
                mask=r.mask,
                bbox=r.bbox,
                mask_area=r.area,
                sam_score=r.quality,
            )
            for i, r in enumerate(result_records)
        ]

    def _occlusion_proxy_recovery(
        self,
        kept: List[_MaskRecord],
        rejected: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> Tuple[List[_MaskRecord], dict]:
        """Re-admit SAM masks that partially overlap kept objects (occlusion proxy)."""
        if not kept or not rejected:
            return kept, {"enabled": True, "recovered": 0, "candidates": len(rejected)}
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] /= 255.0
        hsv[:, :, 2] /= 255.0
        ground_v = _estimate_ground_v(hsv, kept)
        recovered: List[_MaskRecord] = []
        for cand in rejected:
            if cand.area < self.small_object_area_floor:
                continue
            max_iou = 0.0
            for k in kept + recovered:
                inter = int((cand.mask & k.mask).sum())
                union = int((cand.mask | k.mask).sum())
                max_iou = max(max_iou, inter / max(union, 1))
            if max_iou < self.occlusion_proxy_iou_min or max_iou > self.occlusion_proxy_iou_max:
                continue
            if self._is_shadow_record(cand, hsv, kept, ground_v):
                continue
            if _mask_compactness(cand.mask) < 0.35:
                continue
            recovered.append(cand)
        if recovered:
            logger.info("[Stage 1] Occlusion-proxy recovery added %d masks", len(recovered))
            kept = kept + recovered
            kept = self._filter_post_split(kept, img_rgb, img_h, img_w, image_area)
        return kept, {
            "enabled": True,
            "candidates": len(rejected),
            "recovered": len(recovered),
        }

    def _depth_gap_cc_recovery(
        self,
        kept: List[_MaskRecord],
        img_rgb: np.ndarray,
        point_map: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> Tuple[List[_MaskRecord], dict]:
        """Add chromatic CC proposals in high depth-variance, low-coverage grid cells."""
        grid = max(2, int(self.depth_std_grid))
        cell_h = img_h / grid
        cell_w = img_w / grid
        H_pm, W_pm = point_map.shape[:2]
        gap_cells = np.zeros((grid, grid), dtype=bool)
        for gi in range(grid):
            for gj in range(grid):
                y0 = int(gi * cell_h)
                y1 = int((gi + 1) * cell_h)
                x0 = int(gj * cell_w)
                x1 = int((gj + 1) * cell_w)
                ys0 = int(y0 * H_pm / max(img_h, 1))
                ys1 = int(y1 * H_pm / max(img_h, 1))
                xs0 = int(x0 * W_pm / max(img_w, 1))
                xs1 = int(x1 * W_pm / max(img_w, 1))
                patch = point_map[ys0:ys1, xs0:xs1]
                valid = np.isfinite(patch).all(axis=-1)
                if int(valid.sum()) < 20:
                    continue
                z = patch[valid, 2]
                depth_std = float(np.std(z))
                if depth_std < self.depth_std_thresh:
                    continue
                cell_mask = np.zeros((img_h, img_w), dtype=bool)
                cell_mask[y0:y1, x0:x1] = True
                covered = np.zeros((img_h, img_w), dtype=bool)
                for r in kept:
                    covered |= r.mask
                cell_area = max(int(cell_mask.sum()), 1)
                coverage = float((covered & cell_mask).sum()) / cell_area
                if coverage <= self.depth_gap_coverage_max:
                    gap_cells[gi, gj] = True

        if not gap_cells.any():
            return kept, {"enabled": True, "gap_cells": 0, "added": 0}

        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        floor_row = int(0.88 * img_h)
        min_area = max(int(self.cc_min_area_frac * image_area), self.small_object_area_floor, 1)
        gap_region = np.zeros((img_h, img_w), dtype=bool)
        for gi in range(grid):
            for gj in range(grid):
                if not gap_cells[gi, gj]:
                    continue
                y0, y1 = int(gi * cell_h), int((gi + 1) * cell_h)
                x0, x1 = int(gj * cell_w), int((gj + 1) * cell_w)
                gap_region[y0:y1, x0:x1] = True
        fg = (sat >= self.cc_min_saturation) & (val > 35) & (val < 245) & gap_region
        fg[floor_row:, :] = False
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg.astype(np.uint8), connectivity=8,
        )
        added: List[_MaskRecord] = []
        hsv_f = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv_f[:, :, 1] /= 255.0
        hsv_f[:, :, 2] /= 255.0
        ground_v = _estimate_ground_v(hsv_f, kept if kept else [])
        for label in range(1, n_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area or area > self.bg_area_frac * image_area:
                continue
            mask = labels == label
            if _mask_compactness(mask) < 0.30:
                continue
            bbox = _mask_to_bbox(mask, None)
            if bbox is None:
                continue
            rec = _MaskRecord(mask, bbox, area, 0.72, 0.72)
            max_iou = 0.0
            for k in kept + added:
                inter = int((rec.mask & k.mask).sum())
                union = int((rec.mask | k.mask).sum())
                max_iou = max(max_iou, inter / max(union, 1))
            if max_iou > self.depth_gap_recovery_iou_max:
                continue
            if self._is_shadow_record(rec, hsv_f, kept if kept else [rec], ground_v):
                continue
            added.append(rec)

        if added:
            logger.info(
                "[Stage 1] Depth-gap CC recovery added %d masks in %d gap cells",
                len(added), int(gap_cells.sum()),
            )
            kept = kept + added
            kept = self._filter_post_split(kept, img_rgb, img_h, img_w, image_area)
        return kept, {
            "enabled": True,
            "gap_cells": int(gap_cells.sum()),
            "candidates": n_labels - 1,
            "added": len(added),
        }

    def _sparse_region_mask(
        self,
        records: List[_MaskRecord],
        img_h: int,
        img_w: int,
    ) -> np.ndarray:
        """Grid cells with below-median mask coverage — candidates for high-res SAM2."""
        grid = max(2, int(self.multiscale_grid))
        cell_h = img_h / grid
        cell_w = img_w / grid
        coverage = np.zeros((grid, grid), dtype=np.float64)
        for rec in records:
            cx, cy = _mask_centroid(rec.mask)
            gi = min(grid - 1, int(cy / max(cell_h, 1e-6)))
            gj = min(grid - 1, int(cx / max(cell_w, 1e-6)))
            coverage[gi, gj] += rec.area
        med = float(np.median(coverage[coverage > 0])) if (coverage > 0).any() else 0.0
        thresh = med * self.multiscale_sparse_ratio if med > 0 else 0.0
        sparse = np.zeros((img_h, img_w), dtype=bool)
        for gi in range(grid):
            for gj in range(grid):
                if coverage[gi, gj] <= thresh:
                    y0, y1 = int(gi * cell_h), int((gi + 1) * cell_h)
                    x0, x1 = int(gj * cell_w), int((gj + 1) * cell_w)
                    sparse[y0:y1, x0:x1] = True
        return sparse

    def _multiscale_recovery(
        self,
        kept: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> Tuple[List[_MaskRecord], dict]:
        """Second SAM2 pass at higher resolution on sparse grid regions."""
        if self._generator is None:
            return kept, {"enabled": True, "added": 0, "skipped": "no_generator"}
        sparse = self._sparse_region_mask(kept, img_h, img_w)
        if not sparse.any():
            return kept, {"enabled": True, "added": 0, "sparse_cells": 0}

        scale = float(self.multiscale_scale)
        up_w, up_h = int(round(img_w * scale)), int(round(img_h * scale))
        up_rgb = cv2.resize(img_rgb, (up_w, up_h), interpolation=cv2.INTER_LINEAR)
        raw2 = self._generator.generate(up_rgb)
        small_floor = max(int(self.small_object_area_floor), 1)
        min_pixels = max(int(self.min_area_frac * image_area), self.min_mask_area, 1)

        added: List[_MaskRecord] = []
        for ann in raw2:
            mask_up = ann["segmentation"].astype(bool)
            area_up = int(mask_up.sum())
            if area_up < small_floor:
                continue
            mask = cv2.resize(
                mask_up.astype(np.uint8), (img_w, img_h), interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            area = int(mask.sum())
            if area < small_floor:
                continue
            cx, cy = _mask_centroid(mask)
            if not sparse[int(cy), int(cx)]:
                continue
            bbox = _mask_to_bbox(mask, None)
            if bbox is None:
                continue
            pred_iou = float(ann.get("predicted_iou", 0.88))
            stability = float(ann.get("stability_score", pred_iou))
            rec = _MaskRecord(mask, bbox, area, pred_iou, stability)
            max_iou = 0.0
            for k in kept + added:
                inter = int((rec.mask & k.mask).sum())
                union = int((rec.mask | k.mask).sum())
                max_iou = max(max_iou, inter / max(union, 1))
            if max_iou > self.second_pass_iou_max:
                continue
            if area >= min_pixels or area >= small_floor:
                added.append(rec)

        if added:
            logger.info("[Stage 1] Multiscale SAM2 added %d masks in sparse regions", len(added))
            kept = kept + added
            kept = self._filter_post_split(kept, img_rgb, img_h, img_w, image_area)
        return kept, {
            "enabled": True,
            "added": len(added),
            "scale": scale,
            "raw_highres": len(raw2),
        }

    def _add_cc_proposals(
        self,
        kept: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> Tuple[List[_MaskRecord], dict]:
        """CLEVR chromatic foreground CCs as mask proposals."""
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        floor_row = int(0.88 * img_h)
        fg = (sat >= self.cc_min_saturation) & (val > 35) & (val < 245)
        fg[floor_row:, :] = False
        min_area = max(int(self.cc_min_area_frac * image_area), self.small_object_area_floor, 1)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            fg.astype(np.uint8), connectivity=8,
        )
        added: List[_MaskRecord] = []
        hsv_f = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv_f[:, :, 1] /= 255.0
        hsv_f[:, :, 2] /= 255.0
        ground_v = _estimate_ground_v(hsv_f, kept) if kept else 0.5
        for label in range(1, n_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < min_area or area > self.bg_area_frac * image_area:
                continue
            mask = labels == label
            compact = _mask_compactness(mask)
            if compact < 0.30:
                continue
            bbox = _mask_to_bbox(mask, None)
            if bbox is None:
                continue
            rec = _MaskRecord(mask, bbox, area, 0.75, 0.75)
            max_iou = 0.0
            for k in kept + added:
                inter = int((rec.mask & k.mask).sum())
                union = int((rec.mask | k.mask).sum())
                max_iou = max(max_iou, inter / max(union, 1))
            if max_iou > self.coverage_recovery_iou_max:
                continue
            if self._is_shadow_record(rec, hsv_f, kept if kept else [rec], ground_v):
                continue
            added.append(rec)

        if added:
            logger.info("[Stage 1] CC proposals added %d chromatic foreground masks", len(added))
            kept = kept + added
            kept = self._filter_post_split(kept, img_rgb, img_h, img_w, image_area)
        return kept, {"enabled": True, "added": len(added), "candidates": n_labels - 1}

    def _coverage_recovery(
        self,
        kept: List[_MaskRecord],
        rejected: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> Tuple[List[_MaskRecord], dict]:
        """Re-admit rejected masks when foreground coverage is low."""
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] /= 255.0
        hsv[:, :, 2] /= 255.0
        sat = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
        val = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
        fg = (sat >= 30) & (val > 30) & (val < 250)
        fg[int(0.88 * img_h):, :] = False
        foreground_area = max(int(fg.sum()), 1)
        covered = np.zeros((img_h, img_w), dtype=bool)
        for r in kept:
            covered |= r.mask
        coverage = float(covered.sum()) / foreground_area

        if coverage >= self.coverage_min_ratio or not rejected:
            return kept, {
                "enabled": True,
                "coverage": round(coverage, 4),
                "recovered": 0,
                "triggered": False,
            }

        ground_v = _estimate_ground_v(hsv, kept if kept else rejected)
        recovered: List[_MaskRecord] = []
        seen: set = set()
        for cand in rejected:
            cid = id(cand.mask.tobytes())
            if cid in seen:
                continue
            seen.add(cid)
            if cand.area < self.small_object_area_floor:
                continue
            max_iou = 0.0
            for k in kept + recovered:
                inter = int((cand.mask & k.mask).sum())
                union = int((cand.mask | k.mask).sum())
                max_iou = max(max_iou, inter / max(union, 1))
            if max_iou > self.coverage_recovery_iou_max:
                continue
            med_s = _median_hsv_channel(hsv, cand.mask, 1)
            if med_s < self.second_pass_chromatic_min and _mask_compactness(cand.mask) < self.shadow_preserve_compactness_min:
                continue
            if self._is_shadow_record(cand, hsv, kept, ground_v):
                continue
            recovered.append(cand)

        if recovered:
            logger.info(
                "[Stage 1] Coverage recovery (%.2f < %.2f) re-admitted %d masks",
                coverage, self.coverage_min_ratio, len(recovered),
            )
            kept = kept + recovered
            kept = self._filter_post_split(kept, img_rgb, img_h, img_w, image_area)
        return kept, {
            "enabled": True,
            "coverage": round(coverage, 4),
            "recovered": len(recovered),
            "triggered": coverage < self.coverage_min_ratio,
            "rejected_pool": len(rejected),
        }

    def _second_pass_small_recovery(
        self,
        kept: List[_MaskRecord],
        raw_pool: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> Tuple[List[_MaskRecord], dict]:
        """Re-admit SAM masks dropped by primary filters when chromatic and non-shadow."""
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] /= 255.0
        hsv[:, :, 2] /= 255.0
        reference = kept if kept else raw_pool
        ground_v = _estimate_ground_v(hsv, reference)

        recovered: List[_MaskRecord] = []
        rejected_overlap = 0
        rejected_containment = 0
        rejected_shadow = 0
        for cand in raw_pool:
            if cand.area < self.small_object_area_floor:
                continue
            max_iou = 0.0
            max_containment = 0.0
            cand_area = max(int(cand.mask.sum()), 1)
            for k in kept:
                inter = int((cand.mask & k.mask).sum())
                union = int((cand.mask | k.mask).sum())
                iou = inter / max(union, 1)
                max_iou = max(max_iou, iou)
                max_containment = max(max_containment, inter / cand_area)
            if max_iou > self.second_pass_iou_max:
                rejected_overlap += 1
                continue
            if max_containment > self.second_pass_containment_max:
                rejected_containment += 1
                continue
            med_s = _median_hsv_channel(hsv, cand.mask, 1)
            med_v = _median_hsv_channel(hsv, cand.mask, 2)
            compact = _mask_compactness(cand.mask)
            chromatic_ok = med_s >= self.second_pass_chromatic_min
            achromatic_object_ok = (
                compact >= self.shadow_preserve_compactness_min
                and med_v >= self.shadow_dark_value_max
                and cand.area < self.bg_area_frac * image_area
            )
            if not chromatic_ok and not achromatic_object_ok:
                rejected_shadow += 1
                continue
            if self._is_shadow_record(cand, hsv, kept, ground_v):
                rejected_shadow += 1
                continue
            recovered.append(cand)
        if recovered:
            logger.info("[Stage 1] Second-pass recovered %d objects from raw SAM pool", len(recovered))
            kept = kept + recovered
        report = {
            "second_pass_enabled": True,
            "candidates": len(raw_pool),
            "recovered": len(recovered),
            "rejected_overlap": rejected_overlap,
            "rejected_containment": rejected_containment,
            "rejected_shadow": rejected_shadow,
            "final_count": len(kept),
        }
        return kept, report

    def _split_merged_masks(
        self,
        records: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> List[_MaskRecord]:
        if not records:
            return records

        min_pixels = max(int(self.split_min_component_pixels), 1)
        out: List[_MaskRecord] = []
        n_split = 0

        for rec in records:
            parts = _split_single_mask(
                rec,
                img_rgb,
                min_pixels=min_pixels,
                min_frac=self.split_min_component_frac,
                color_delta_e=self.split_color_delta_e,
                enable_cc=self.split_enable_cc,
                enable_color=self.split_enable_color,
            )
            if len(parts) > 1:
                n_split += 1
            out.extend(parts)

        if n_split:
            n_in = len(records)
            out = self._filter_post_split(out, img_rgb, img_h, img_w, image_area)
            logger.info(
                "[split] cc/color: split %d/%d masks → %d records after re-filter",
                n_split, n_in, len(out),
            )
        return out

    def _filter_post_split(
        self,
        records: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> List[_MaskRecord]:
        """Re-filter after split — containment/IoU only (skip shadow/background)."""
        min_pixels = max(int(self.min_area_frac * image_area), self.min_mask_area, 1)
        records = [r for r in records if r.area >= min_pixels]
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] /= 255.0
        hsv[:, :, 2] /= 255.0
        records = self._filter_containment(records, image_area)
        records = self._filter_highlight_fragments(records, hsv, img_h, img_w, image_area)
        records = self._filter_bbox_overlap_duplicates(records)
        records = self._filter_iou_nms(records)
        return records

    def _filter_masks(
        self,
        records: List[_MaskRecord],
        img_rgb: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> List[_MaskRecord]:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] /= 255.0
        hsv[:, :, 2] /= 255.0

        # Step 0 — area floor
        min_pixels = max(int(self.min_area_frac * image_area), self.min_mask_area, 1)
        n_in = len(records)
        records = [r for r in records if r.area >= min_pixels]
        logger.info(
            "[filter] area_floor: entered %d, removed %d (area < %d px, %.4f of image)",
            n_in, n_in - len(records), min_pixels, self.min_area_frac,
        )

        # Step 1 — containment (highlights / reflections / face splits)
        n_in = len(records)
        records = self._filter_containment(records, image_area)
        logger.info(
            "[filter] containment: entered %d, removed %d (highlight/reflection/face-split)",
            n_in, n_in - len(records),
        )

        # Step 1b — specular highlight / centroid-duplicate fragments
        n_in = len(records)
        records = self._filter_highlight_fragments(records, hsv, img_h, img_w, image_area)
        logger.info(
            "[filter] highlight_fragments: entered %d, removed %d",
            n_in, n_in - len(records),
        )

        n_in = len(records)
        records = self._filter_bbox_overlap_duplicates(records)
        logger.info(
            "[filter] bbox_dup: entered %d, removed %d",
            n_in, n_in - len(records),
        )

        # Step 2 — mask IoU NMS
        n_in = len(records)
        records = self._filter_iou_nms(records)
        logger.info(
            "[filter] iou_nms: entered %d, removed %d (near-duplicate, tau=%.2f)",
            n_in, n_in - len(records), self.tau_iou,
        )

        # Step 3 — cast shadows
        n_in = len(records)
        records = self._filter_shadows(records, hsv, img_h, img_w)
        logger.info(
            "[filter] shadow: entered %d, removed %d",
            n_in, n_in - len(records),
        )

        # Step 4 — background / ground plane
        n_in = len(records)
        records = self._filter_background(records, hsv, img_h, img_w, image_area)
        logger.info(
            "[filter] background: entered %d, removed %d",
            n_in, n_in - len(records),
        )

        return records

    def _containment_threshold(self, area: int, image_area: int) -> float:
        small_cutoff = max(int(self.small_mask_area_frac * image_area), 1)
        if area <= small_cutoff:
            return self.tau_contain_small
        return self.tau_contain

    def _filter_containment(
        self, records: List[_MaskRecord], image_area: Optional[int] = None,
    ) -> List[_MaskRecord]:
        if len(records) < 2:
            return records
        if image_area is None:
            image_area = max(sum(r.area for r in records), 1)
        _, areas, inter = _mask_overlap_matrices(records)
        contain = inter / np.maximum(areas[:, None], 1)
        smaller = areas[:, None] < areas[None, :]
        remove = np.zeros(len(records), dtype=bool)
        for i in range(len(records)):
            if remove[i]:
                continue
            thresh = self._containment_threshold(int(areas[i]), image_area)
            if (smaller[i] & (contain[i] > thresh)).any():
                remove[i] = True
        return [r for r, drop in zip(records, remove) if not drop]

    def _filter_highlight_fragments(
        self,
        records: List[_MaskRecord],
        hsv: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> List[_MaskRecord]:
        """Drop small specular highlights and centroid-near duplicates inside larger masks."""
        if len(records) < 2:
            return records
        v_chan = hsv[:, :, 2] if hsv.ndim == 3 else None

        areas = np.array([r.area for r in records], dtype=np.float64)
        centroids = np.array([_mask_centroid(r.mask) for r in records], dtype=np.float64)
        diag = float(np.hypot(img_w, img_h))
        dup_dist = self.centroid_dup_dist_frac * diag
        highlight_max_area = max(int(self.highlight_area_frac * image_area), 1)

        _, _, inter = _mask_overlap_matrices(records)
        contain = inter / np.maximum(areas[:, None], 1)

        remove = np.zeros(len(records), dtype=bool)
        for i, rec in enumerate(records):
            if remove[i]:
                continue
            ai = int(areas[i])
            if ai > highlight_max_area:
                continue
            cx, cy = centroids[i]

            if v_chan is not None and ai <= highlight_max_area:
                ys, xs = np.where(rec.mask)
                if ys.size > 0 and float(v_chan[ys, xs].mean()) >= self.highlight_v_min:
                    remove[i] = True
                    continue

            for j in range(len(records)):
                if i == j or areas[j] <= areas[i]:
                    continue
                dist = float(np.hypot(cx - centroids[j][0], cy - centroids[j][1]))
                if dist > dup_dist:
                    continue
                thresh = self._containment_threshold(ai, image_area)
                if contain[i, j] > thresh or (contain[i, j] > 0.35 and dist < dup_dist * 0.5):
                    remove[i] = True
                    break
        return [r for r, drop in zip(records, remove) if not drop]

    @staticmethod
    def _bbox_iou_matrix(records: List[_MaskRecord]) -> Tuple[np.ndarray, np.ndarray]:
        boxes = np.array([r.bbox for r in records], dtype=np.float64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        areas = np.maximum(areas, 1.0)
        n = len(records)
        iou = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                x1 = max(boxes[i, 0], boxes[j, 0])
                y1 = max(boxes[i, 1], boxes[j, 1])
                x2 = min(boxes[i, 2], boxes[j, 2])
                y2 = min(boxes[i, 3], boxes[j, 3])
                inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                union = areas[i] + areas[j] - inter
                val = inter / max(union, 1.0)
                iou[i, j] = iou[j, i] = val
        return iou, areas

    def _filter_bbox_overlap_duplicates(self, records: List[_MaskRecord]) -> List[_MaskRecord]:
        """BBox NMS: drop lower-quality mask when boxes overlap heavily."""
        if len(records) < 2:
            return records
        iou, bbox_areas = self._bbox_iou_matrix(records)
        order = np.argsort([-r.quality for r in records])
        keep_idx: List[int] = []
        for idx in order:
            drop = False
            for k in keep_idx:
                iou_val = float(iou[idx, k])
                if iou_val >= self.tau_bbox_iou:
                    drop = True
                    break
                if bbox_areas[idx] < bbox_areas[k]:
                    if (
                        iou_val >= self.bbox_dup_iou
                        and bbox_areas[idx] < self.bbox_dup_area_ratio * bbox_areas[k]
                    ):
                        drop = True
                        break
            if not drop:
                keep_idx.append(int(idx))
        keep_set = set(keep_idx)
        return [records[i] for i in range(len(records)) if i in keep_set]

    def _filter_iou_nms(self, records: List[_MaskRecord]) -> List[_MaskRecord]:
        if len(records) < 2:
            return records
        _, areas, inter = _mask_overlap_matrices(records)
        union = areas[:, None] + areas[None, :] - inter
        iou = np.divide(inter, np.maximum(union, 1), dtype=np.float64)

        order = np.argsort([-r.quality for r in records])
        keep_idx: List[int] = []
        for idx in order:
            drop = False
            for k in keep_idx:
                iou_val = float(iou[idx, k])
                smaller = areas[idx] < areas[k]
                if smaller and areas[idx] < self.bbox_dup_area_ratio * areas[k]:
                    thresh = self.tau_iou_small
                else:
                    thresh = self.tau_iou
                if iou_val > thresh:
                    drop = True
                    break
            if not drop:
                keep_idx.append(int(idx))
        keep_set = set(keep_idx)
        return [records[i] for i in range(len(records)) if i in keep_set]

    def _is_shadow_record(
        self,
        rec: _MaskRecord,
        hsv: np.ndarray,
        reference: List[_MaskRecord],
        ground_v: float,
        *,
        skip_idx: Optional[int] = None,
    ) -> bool:
        """True when mask looks like a cast shadow (desaturated/dark, below larger objects)."""
        med_s = _median_hsv_channel(hsv, rec.mask, 1)
        med_v = _median_hsv_channel(hsv, rec.mask, 2)
        compact = _mask_compactness(rec.mask)
        image_area = rec.mask.shape[0] * rec.mask.shape[1]
        small_enough = rec.area < self.bg_area_frac * image_area
        if compact >= self.shadow_preserve_compactness_min:
            if med_s >= self.shadow_chromatic_min:
                return False
            # Achromatic CLEVR props (e.g. gray sphere) — compact, lit, not floor-scale.
            if med_v >= self.shadow_dark_value_max and small_enough:
                return False
        low_sat = med_s < self.s_thresh
        darker_than_floor = med_v < (ground_v - self.v_margin)
        low_solidity = _mask_solidity(rec.mask) < self.solidity_thresh
        cy = _mask_centroid(rec.mask)[1]
        ref_centroids = np.array([_mask_centroid(r.mask) for r in reference], dtype=np.float64)
        ref_areas = np.array([r.area for r in reference], dtype=np.float64)
        below_larger = False
        for j, other in enumerate(reference):
            if skip_idx is not None and j == skip_idx:
                continue
            if ref_areas[j] <= rec.area:
                continue
            if cy > ref_centroids[j, 1]:
                below_larger = True
                break
        if low_sat and darker_than_floor and (low_solidity or below_larger):
            return True
        if below_larger and med_v < self.shadow_dark_value_max:
            return True
        return False

    def _filter_shadows(
        self,
        records: List[_MaskRecord],
        hsv: np.ndarray,
        img_h: int,
        img_w: int,
    ) -> List[_MaskRecord]:
        if not records:
            return records

        ground_v = _estimate_ground_v(hsv, records)
        remove = np.zeros(len(records), dtype=bool)
        for i, rec in enumerate(records):
            if self._is_shadow_record(rec, hsv, records, ground_v, skip_idx=i):
                remove[i] = True
        return [r for r, drop in zip(records, remove) if not drop]

    def _filter_background(
        self,
        records: List[_MaskRecord],
        hsv: np.ndarray,
        img_h: int,
        img_w: int,
        image_area: int,
    ) -> List[_MaskRecord]:
        if not records:
            return records
        border = _image_border_mask(img_h, img_w, margin=2)
        border_count = int(border.sum())
        keep: List[_MaskRecord] = []
        for rec in records:
            if rec.area > self.bg_area_frac * image_area:
                continue
            if border_count > 0:
                border_cover = float(rec.mask[border].sum()) / border_count
                if border_cover > self.bg_border_frac:
                    med_s = _median_hsv_channel(hsv, rec.mask, 1)
                    # Floor/background strips are wide and desaturated; colored objects on
                    # the ground plane may touch the border but retain saturation.
                    if med_s < 0.22:
                        continue
            keep.append(rec)
        return keep

    def save_outputs(
        self,
        masks: List[AmgMask],
        image: Image.Image,
        output_dir: Path,
        image_path: str,
    ) -> Path:
        output_dir = Path(output_dir)
        masks_dir = output_dir / "masks"
        crops_dir = masks_dir / "crops"
        masks_dir.mkdir(parents=True, exist_ok=True)
        crops_dir.mkdir(parents=True, exist_ok=True)

        img_rgb = np.array(image.convert("RGB"))
        for m in masks:
            mask_fname = f"{m.id}_mask.png"
            crop_fname = f"{m.id}_crop.png"
            Image.fromarray((m.mask * 255).astype(np.uint8), mode="L").save(masks_dir / mask_fname)

            x1, y1, x2, y2 = [int(round(v)) for v in m.bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(image.width, x2), min(image.height, y2)
            crop = img_rgb[y1:y2, x1:x2].copy()
            crop[~m.mask[y1:y2, x1:x2]] = 0
            Image.fromarray(crop).save(crops_dir / crop_fname)
            m.mask_path = str(Path("masks") / mask_fname)
            m.crop_path = str(Path("masks") / "crops" / crop_fname)

        payload = {
            "image_path": str(image_path),
            "image_size": [image.height, image.width],
            "discovery": "sam2_amg",
            "masks": [m.to_dict() for m in masks],
            "num_masks": len(masks),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        json_path = output_dir / "masks.json"
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        return json_path

    def visualize(
        self,
        image: Image.Image,
        masks: List[AmgMask],
        output_dir: Path,
        overlay_path: Path | None = None,
    ) -> Path:
        from graphspar3d.musep.models.sam2_adapter import MaskResult, Sam2Adapter

        adapter = Sam2Adapter()
        pseudo = [
            MaskResult(
                id=m.id, label="object", confidence=-1.0, bbox=m.bbox,
                area=m.mask_area, mask=m.mask, sam_score=m.sam_score,
            )
            for m in masks
        ]
        target = overlay_path or (Path(output_dir) / "mask_overlay.png")
        return adapter.visualize(image, pseudo, output_dir, output_path=target)


def _mask_to_bbox(mask: np.ndarray, sam_bbox: Optional[list]) -> Optional[List[float]]:
    if sam_bbox is not None:
        x, y, w, h = sam_bbox
        return [float(x), float(y), float(x + w), float(y + h)]
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0]


def _mask_overlap_matrices(
    records: List[_MaskRecord],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    stack = np.stack([r.mask for r in records], axis=0)
    flat = stack.reshape(len(records), -1).astype(np.uint8)
    areas = np.array([r.area for r in records], dtype=np.float64)
    inter = flat.astype(np.float64) @ flat.T.astype(np.float64)
    return stack, areas, inter


def _mask_centroid(mask: np.ndarray) -> Tuple[float, float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return 0.0, 0.0
    return float(xs.mean()), float(ys.mean())


def _mask_solidity(mask: np.ndarray) -> float:
    area = int(mask.sum())
    if area == 0:
        return 0.0
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 1.0
    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    return area / hull_area if hull_area > 0 else 1.0


def _median_hsv_channel(hsv: np.ndarray, mask: np.ndarray, channel: int) -> float:
    vals = hsv[:, :, channel][mask]
    return float(np.median(vals)) if vals.size else 0.0


def _estimate_ground_v(hsv: np.ndarray, records: List[_MaskRecord]) -> float:
    union = np.zeros(hsv.shape[:2], dtype=bool)
    for r in records:
        union |= r.mask
    background = ~union
    v_bg = hsv[:, :, 2][background]
    if v_bg.size >= 100:
        return float(np.median(v_bg))
    largest = max(records, key=lambda r: r.area)
    return _median_hsv_channel(hsv, largest.mask, 2)


def _centroid_below_larger(
    cy: float,
    idx: int,
    records: List[_MaskRecord],
    centroids: np.ndarray,
) -> bool:
    area_i = records[idx].area
    for j, rec in enumerate(records):
        if j == idx or rec.area <= area_i:
            continue
        if cy > centroids[j, 1]:
            return True
    return False


def _image_border_mask(img_h: int, img_w: int, margin: int = 2) -> np.ndarray:
    m = max(1, margin)
    border = np.zeros((img_h, img_w), dtype=bool)
    border[:m, :] = True
    border[-m:, :] = True
    border[:, :m] = True
    border[:, -m:] = True
    return border


# ── Multi-object mask splitting ───────────────────────────────────────────────


def _record_from_submask(sub: np.ndarray, parent: _MaskRecord) -> _MaskRecord:
    sub = sub.astype(bool)
    area = int(sub.sum())
    bbox = _mask_to_bbox(sub, None)
    if bbox is None:
        bbox = list(parent.bbox)
    return _MaskRecord(sub, bbox, area, parent.predicted_iou, parent.stability_score)


def _split_single_mask(
    rec: _MaskRecord,
    img_rgb: np.ndarray,
    *,
    min_pixels: int,
    min_frac: float,
    color_delta_e: float,
    enable_cc: bool,
    enable_color: bool,
) -> List[_MaskRecord]:
    """Split one mask when CC or color evidence indicates multiple objects."""
    if not _mask_may_contain_multiple(rec.mask, img_rgb):
        return [rec]

    parent_area = max(rec.area, 1)
    min_area = max(min_pixels, int(min_frac * parent_area))

    if enable_cc:
        cc_parts = _connected_component_splits(rec.mask, min_area)
        if len(cc_parts) >= 2:
            return [_record_from_submask(p, rec) for p in cc_parts]

    if enable_color:
        color_parts = _color_cluster_split_mask(
            rec.mask, img_rgb, min_area=min_area, min_frac=min_frac, delta_e_min=color_delta_e,
        )
        if color_parts and _validate_color_split(color_parts, img_rgb, parent_area, min_frac):
            return [_record_from_submask(p, rec) for p in color_parts]

    return [rec]


def _mask_may_contain_multiple(mask: np.ndarray, img_rgb: np.ndarray) -> bool:
    """Cheap gate — skip split attempts on tiny or uniform masks."""
    area = int(mask.sum())
    if area < 200:
        return False
    num_cc = cv2.connectedComponents(mask.astype(np.uint8))[0] - 1
    if num_cc >= 2:
        return True
    return _color_bimodal_hint(mask, img_rgb)


def _color_bimodal_hint(mask: np.ndarray, img_rgb: np.ndarray) -> bool:
    ys, xs = np.where(mask)
    if len(xs) < 120:
        return False
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = lab[ys, xs]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 16, 0.5)
    _, labels, centers = cv2.kmeans(
        feats, 2, None, criteria, 3, cv2.KMEANS_PP_CENTERS,
    )
    if float(np.linalg.norm(centers[0] - centers[1])) < 12.0:
        return False
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sats = []
    for cluster_id in (0, 1):
        sel = labels.ravel() == cluster_id
        s = hsv[:, :, 1][ys[sel], xs[sel]] / 255.0
        sats.append(float(np.median(s)) if s.size else 0.0)
    if min(sats) < 0.20 and max(sats) > 0.30:
        return True
    hues = []
    for cluster_id in (0, 1):
        sel = labels.ravel() == cluster_id
        h = hsv[:, :, 0][ys[sel], xs[sel]]
        s = hsv[:, :, 1][ys[sel], xs[sel]] / 255.0
        sat = s > 0.15
        if int(sat.sum()) < 25:
            continue
        hues.append(float(np.median(h[sat])))
    if len(hues) == 2:
        dh = abs(hues[0] - hues[1])
        dh = min(dh, 180.0 - dh)
        return dh >= 14.0
    return False


def _validate_color_split(
    parts: List[np.ndarray],
    img_rgb: np.ndarray,
    parent_area: int,
    min_frac: float,
) -> bool:
    if len(parts) < 2:
        return False
    if any(int(p.sum()) < max(80, int(min_frac * parent_area)) for p in parts):
        return False
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    sats = [float(np.median(hsv[:, :, 1][p] / 255.0)) for p in parts]
    if min(sats) < 0.20 and max(sats) > 0.30:
        return True
    hues = []
    for p in parts:
        s = hsv[:, :, 1][p] / 255.0
        sat = s > 0.15
        if int(sat.sum()) < 20:
            continue
        hues.append(float(np.median(hsv[:, :, 0][p][sat])))
    if len(hues) == 2:
        dh = abs(hues[0] - hues[1])
        dh = min(dh, 180.0 - dh)
        return dh >= 14.0
    return False


def _mask_compactness(mask: np.ndarray) -> float:
    """4π·area/perimeter² — 1.0 for a circle; low for spindly fragments."""
    fg = mask.astype(np.uint8)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    c = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    perim = float(cv2.arcLength(c, True))
    if perim < 1e-6 or area < 1.0:
        return 0.0
    return float(4.0 * np.pi * area / (perim * perim))


def _depth_split_should_merge(
    parts: List[np.ndarray],
    parent_mask: np.ndarray,
    *,
    merge_overlap_min: float,
    sibling_overlap_merge_min: float,
) -> bool:
    """Reject split when fragments still describe one connected object."""
    if len(parts) < 2:
        return True
    union = parts[0].copy()
    for p in parts[1:]:
        union |= p
    parent_area = max(int(parent_mask.sum()), 1)
    union_area = max(int(union.sum()), 1)
    inter = int((union & parent_mask).sum())
    iou = inter / max(parent_area + union_area - inter, 1)
    if union_area >= int(0.95 * parent_area) and iou >= merge_overlap_min:
        return True
    sib_inter = int((parts[0] & parts[1]).sum())
    min_part = max(min(int(p.sum()) for p in parts), 1)
    if sib_inter / min_part >= sibling_overlap_merge_min:
        return True
    # Touching siblings: dilate one pixel and test overlap
    k = np.ones((3, 3), np.uint8)
    dil0 = cv2.dilate(parts[0].astype(np.uint8), k, iterations=1).astype(bool)
    if int((dil0 & parts[1]).sum()) > 0 and iou >= merge_overlap_min * 0.9:
        return True
    return False


def _cluster_depth_separation(
    parts: List[np.ndarray],
    point_map: np.ndarray,
    image_size: Tuple[int, int],
    *,
    min_gap_rel: float,
    min_gap_abs: float,
) -> bool:
    """Require a clear bimodal depth gap between split fragments."""
    H_orig, W_orig = image_size
    H_pm, W_pm = point_map.shape[:2]
    z_vals: List[float] = []
    for part in parts:
        ys, xs = np.where(part)
        if ys.size == 0:
            return False
        ys_pm = np.clip((ys * H_pm / max(H_orig, 1)).astype(np.int32), 0, H_pm - 1)
        xs_pm = np.clip((xs * W_pm / max(W_orig, 1)).astype(np.int32), 0, W_pm - 1)
        pts = point_map[ys_pm, xs_pm]
        valid = np.isfinite(pts).all(axis=1)
        if int(valid.sum()) < 10:
            return False
        z_vals.append(float(np.median(pts[valid, 2])))
    if len(z_vals) < 2:
        return False
    gap = abs(z_vals[0] - z_vals[1])
    z_med = float(np.median(z_vals))
    return gap >= max(min_gap_abs, abs(z_med) * min_gap_rel)


def _validate_depth_split(
    parts: List[np.ndarray],
    parent_mask: np.ndarray,
    img_rgb: np.ndarray,
    image_area: int,
    min_frac: float,
    *,
    min_fragment_area: int,
    min_fragment_area_frac: float,
    compactness_min: float,
    min_gap_rel: float,
    min_gap_abs: float,
    point_map: Optional[np.ndarray] = None,
    image_size: Optional[Tuple[int, int]] = None,
) -> bool:
    """Accept depth splits only with strong bimodal depth, area, and compactness."""
    parent_area = max(int(parent_mask.sum()), 1)
    min_px = max(
        int(min_fragment_area),
        int(min_fragment_area_frac * parent_area),
        int(min_frac * parent_area),
        int(min_frac * image_area),
    )
    areas = [int(p.sum()) for p in parts]
    if any(a < min_px for a in areas):
        return False
    if any(_mask_compactness(p) < compactness_min for p in parts):
        return False
    if point_map is not None and image_size is not None:
        if not _cluster_depth_separation(
            parts, point_map, image_size,
            min_gap_rel=min_gap_rel, min_gap_abs=min_gap_abs,
        ):
            return False
    if not _validate_color_split(parts, img_rgb, parent_area, min_frac):
        ratio = max(areas) / max(min(areas), 1)
        if ratio < 2.5:
            return False
    return True


def _connected_component_splits(mask: np.ndarray, min_area: int) -> List[np.ndarray]:
    mask_u8 = mask.astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    parts: List[np.ndarray] = []
    for label in range(1, n_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        part = labels == label
        parts.append(part)
    return parts


def _color_cluster_split_mask(
    mask: np.ndarray,
    img_rgb: np.ndarray,
    *,
    min_area: int,
    min_frac: float,
    delta_e_min: float,
) -> Optional[List[np.ndarray]]:
    ys, xs = np.where(mask)
    parent_area = max(int(mask.sum()), 1)
    if len(xs) < min_area * 2:
        return None

    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    feats = lab[ys, xs]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 24, 0.5)
    _, labels, centers = cv2.kmeans(
        feats, 2, None, criteria, 4, cv2.KMEANS_PP_CENTERS,
    )
    delta_e = float(np.linalg.norm(centers[0] - centers[1]))
    if delta_e < delta_e_min:
        return None

    parts: List[np.ndarray] = []
    for cluster_id in (0, 1):
        sub = np.zeros(mask.shape, dtype=bool)
        sel = labels.ravel() == cluster_id
        sub[ys[sel], xs[sel]] = True
        sub = _largest_cc(sub)
        area = int(sub.sum())
        if area >= min_area and area >= int(min_frac * parent_area):
            parts.append(sub)

    if len(parts) < 2:
        return None
    return parts


def _depth_cluster_split_mask(
    mask: np.ndarray,
    point_map: np.ndarray,
    image_size: Tuple[int, int],
    *,
    min_pixels: int,
    min_frac: float,
    rel_z_sep: float,
    min_gap_rel: float,
    min_gap_abs: float,
) -> Optional[List[np.ndarray]]:
    H_orig, W_orig = image_size
    H_pm, W_pm = point_map.shape[:2]
    ys, xs = np.where(mask)
    parent_area = max(int(mask.sum()), 1)
    if len(xs) < min_pixels * 2:
        return None

    ys_pm = np.clip((ys * H_pm / max(H_orig, 1)).astype(np.int32), 0, H_pm - 1)
    xs_pm = np.clip((xs * W_pm / max(W_orig, 1)).astype(np.int32), 0, W_pm - 1)
    pts = point_map[ys_pm, xs_pm]
    valid = np.isfinite(pts).all(axis=1)
    if int(valid.sum()) < min_pixels * 2:
        return None

    z = pts[valid, 2].astype(np.float32).reshape(-1, 1)
    z_span = float(z.max() - z.min())
    z_med = float(np.median(z))
    if z_span < max(min_gap_abs, abs(z_med) * min_gap_rel, abs(z_med) * rel_z_sep):
        return None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 24, 0.5)
    _, labels, centers = cv2.kmeans(
        z, 2, None, criteria, 4, cv2.KMEANS_PP_CENTERS,
    )
    z_sep = abs(float(centers[0, 0]) - float(centers[1, 0]))
    if z_sep < max(min_gap_abs, abs(z_med) * min_gap_rel, abs(z_med) * rel_z_sep):
        return None

    valid_ys = ys[valid]
    valid_xs = xs[valid]
    parts: List[np.ndarray] = []
    for cluster_id in (0, 1):
        sub = np.zeros(mask.shape, dtype=bool)
        sel = labels.ravel() == cluster_id
        sub[valid_ys[sel], valid_xs[sel]] = True
        sub = _largest_cc(sub)
        area = int(sub.sum())
        if area >= min_pixels and area >= int(min_frac * parent_area):
            parts.append(sub)

    if len(parts) < 2:
        return None
    return parts


def _largest_cc(mask: np.ndarray) -> np.ndarray:
    mask_u8 = mask.astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best

