"""
Stage 04 — Mask Projection onto VGGT Point Map
================================================
For each segmented object, project its 2D mask onto the VGGT point map
to recover 3D geometry properties.

For each object this stage computes:
    centroid            — mean 3D position [x, y, z] of all mask points
    extent              — [width, height, depth] = [x_range, y_range, z_range]
    visibility_estimate — ratio of mask area to bounding-box area (0..1)
    num_points          — number of valid 3D points under the mask

Fallback (when num_points < min_points_threshold):
    centroid is estimated from 2D bbox centre projected to mean scene depth.
    extent is estimated from 2D bbox size × mean_depth / focal_approx.

Input:  masks.json  +  point_map.npz
Output: objects_3d.json  +  objects_3d_vis.png
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


# ── 3D Object descriptor ──────────────────────────────────────────────────────

@dataclass
class Object3D:
    id: str
    label: str
    centroid: List[float]           # [x, y, z]
    extent: List[float]             # [width, height, depth]
    visibility_estimate: float
    num_points: int
    bbox: List[float]               # 2D [x1, y1, x2, y2]
    fallback_used: bool = False
    geometry_reliability: float = 1.0
    depth_std: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "label": self.label,
            "centroid": [round(float(v), 6) for v in self.centroid],
            "extent": [round(float(v), 6) for v in self.extent],
            "visibility_estimate": round(float(self.visibility_estimate), 4),
            "num_points": int(self.num_points),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "fallback_used": self.fallback_used,
            "geometry_reliability": round(float(self.geometry_reliability), 4),
            "depth_std": round(float(self.depth_std), 6),
            "scale_is_metric": False,
        }


# ── Stage ─────────────────────────────────────────────────────────────────────

class Stage04MaskProjection:
    """
    Projects 2D segmentation masks onto the VGGT point map to extract
    per-object 3D geometry (centroid, extent, visibility).

    No neural network is used in this stage — all operations are numpy.
    """

    def __init__(
        self,
        min_points_threshold: int = 50,
        fallback_to_2d: bool = True,
    ):
        self.min_points_threshold = min_points_threshold
        self.fallback_to_2d = fallback_to_2d

    # ── standard API ──────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """No model to load for this stage."""
        logger.info("[Stage 4] No model required — mask projection uses numpy only.")

    def run_inference(
        self,
        masks_data: List[dict],
        point_map: np.ndarray,
        stage2_output_dir: Path,
        image_size: Tuple[int, int],
        attributes_by_id: Optional[Dict[str, dict]] = None,
    ) -> Dict[str, Object3D]:
        """
        Project masks onto point_map and compute per-object 3D properties.

        Args:
            masks_data:         List of mask dicts from masks.json.
            point_map:          np.ndarray (H_vggt, W_vggt, 3) from Stage 3.
            stage2_output_dir:  Directory where mask PNGs were saved.
            image_size:         (H_orig, W_orig) of the input image.

        Returns:
            Dict mapping object_id → Object3D.
        """
        if point_map.ndim != 3 or point_map.shape[2] != 3:
            raise ValueError(
                f"point_map must be (H, W, 3), got shape {point_map.shape}"
            )

        H_pm, W_pm = point_map.shape[:2]
        H_orig, W_orig = image_size
        logger.info(
            "[Stage 4] Projecting %d masks. point_map=%dx%d, image=%dx%d …",
            len(masks_data), H_pm, W_pm, H_orig, W_orig
        )

        objects: Dict[str, Object3D] = {}
        t0 = time.perf_counter()

        attributes_by_id = attributes_by_id or {}

        for mask_meta in masks_data:
            obj_id = mask_meta["id"]
            attr = attributes_by_id.get(obj_id, {})
            label = attr.get("object_name") or mask_meta.get("label", "object")
            bbox = mask_meta["bbox"]
            mask_path = Path(stage2_output_dir) / mask_meta["mask_path"]

            if not mask_path.exists():
                logger.error(
                    "  Mask PNG not found for %s: %s — skipping.", obj_id, mask_path
                )
                continue

            # Load binary mask at original resolution
            mask_orig = self._load_mask(mask_path, (H_orig, W_orig))

            from graphspar3d.benchmark.analysis.mask_association_strategies import recenter_bbox_on_visible_centroid
            bbox = recenter_bbox_on_visible_centroid(bbox, mask_orig)

            # Visibility: ratio of mask area to bbox area
            bbox_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            visibility = float(mask_orig.sum()) / bbox_area
            visibility = min(1.0, visibility)

            # Resize mask to point map resolution
            mask_pm = self._resize_mask(mask_orig, (H_pm, W_pm))

            # Extract 3D points under mask
            pts = point_map[mask_pm]   # (N, 3)
            valid = np.isfinite(pts).all(axis=1)
            pts = pts[valid]

            if len(pts) >= self.min_points_threshold:
                from graphspar3d.utils.geometry_filter import compute_geometry_stats, filter_depth_outliers

                pts_f = filter_depth_outliers(pts)
                geo = compute_geometry_stats(pts_f)
                centroid = geo["centroid"]
                extent = geo["extent"]
                geometry_reliability = geo["geometry_reliability"]
                depth_std = geo["depth_std"]
                fallback_used = False
            elif self.fallback_to_2d:
                logger.warning(
                    "  %s: only %d valid points (< %d) — using 2D fallback centroid.",
                    obj_id, len(pts), self.min_points_threshold
                )
                centroid, extent = self._fallback_centroid_2d(
                    bbox, point_map, H_orig, W_orig
                )
                geometry_reliability = 0.3
                depth_std = 0.0
                fallback_used = True
            else:
                logger.error(
                    "  %s: insufficient points (%d) and fallback disabled — skipping.",
                    obj_id, len(pts)
                )
                continue

            objects[obj_id] = Object3D(
                id=obj_id,
                label=label,
                centroid=centroid,
                extent=extent,
                visibility_estimate=visibility,
                num_points=int(len(pts)),
                bbox=bbox,
                fallback_used=fallback_used,
                geometry_reliability=geometry_reliability if len(pts) >= self.min_points_threshold else 0.3,
                depth_std=depth_std if len(pts) >= self.min_points_threshold else 0.0,
            )

        elapsed = time.perf_counter() - t0
        logger.info(
            "[Stage 4] Computed 3D properties for %d/%d objects in %.2f s",
            len(objects), len(masks_data), elapsed
        )
        return objects

    def save_outputs(
        self,
        objects: Dict[str, Object3D],
        output_dir: Path,
        image_path: str,
        point_map_shape: Tuple[int, int, int],
    ) -> Path:
        """Save objects_3d.json."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self._canonicalize_object_labels(objects)

        payload = {
            "image_path": str(image_path),
            "point_map_shape": list(point_map_shape),
            "objects": {obj_id: obj.to_dict() for obj_id, obj in objects.items()},
            "num_objects": len(objects),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        out_path = output_dir / "objects_3d.json"
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info("  Saved → %s (%d objects)", out_path, len(objects))
        return out_path

    def visualize(
        self,
        objects: Dict[str, Object3D],
        image_path: Path,
        output_dir: Path,
    ) -> Path:
        """
        Render centroids as 3D scatter coloured by object, with object ids labelled.
        """
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not objects:
            logger.warning("[Stage 4] No objects to visualize.")
            return output_dir / "geometry_overlay.png"

        cmap = plt.get_cmap("tab10")
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection="3d")

        for i, (obj_id, obj) in enumerate(objects.items()):
            x, y, z = obj.centroid
            color = cmap(i % 10)
            ax.scatter(x, y, z, c=[color], s=200, depthshade=True)
            ax.text(x, y, z, f"  {obj_id}\n  {obj.label}", fontsize=7, color="black")

            # Draw extent box as wireframe (scaled by half-extent)
            ex, ey, ez = [e / 2 for e in obj.extent]
            corners = np.array([
                [x - ex, y - ey, z - ez],
                [x + ex, y - ey, z - ez],
                [x + ex, y + ey, z - ez],
                [x - ex, y + ey, z - ez],
                [x - ex, y - ey, z + ez],
                [x + ex, y - ey, z + ez],
                [x + ex, y + ey, z + ez],
                [x - ex, y + ey, z + ez],
            ])
            edges = [
                [0,1],[1,2],[2,3],[3,0],
                [4,5],[5,6],[6,7],[7,4],
                [0,4],[1,5],[2,6],[3,7],
            ]
            for e in edges:
                ax.plot3D(*zip(corners[e[0]], corners[e[1]]), color=color, alpha=0.3, linewidth=1)

        ax.set_xlabel("X (world)"); ax.set_ylabel("Y (world)"); ax.set_zlabel("Z (depth)")
        ax.set_title(f"3D Object Centroids + Extents  |  {len(objects)} objects", fontsize=12)
        plt.tight_layout()

        out_path = output_dir / "geometry_overlay.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Visualization → %s", out_path)
        return out_path

    def unload_model(self) -> None:
        logger.info("[Stage 4] Nothing to unload.")

    # ── convenience ───────────────────────────────────────────────────────────

    def run(
        self,
        masks_json_path: Path,
        npz_path: Path,
        output_dir: Path,
        image_path: Path,
        attributes_json_path: Optional[Path] = None,
    ) -> Dict[str, Object3D]:
        """
        Full stage execution reading directly from saved Stage 2/3 outputs.
        """
        import json as _json

        masks_json_path = Path(masks_json_path)
        npz_path = Path(npz_path)
        output_dir = Path(output_dir)
        image_path = Path(image_path)

        with open(masks_json_path) as f:
            masks_data_full = _json.load(f)
        masks_data = masks_data_full["masks"]
        img_H, img_W = masks_data_full["image_size"]
        stage2_output_dir = masks_json_path.parent

        point_map = np.load(npz_path)["point_map"]

        attributes_by_id: Dict[str, dict] = {}
        if attributes_json_path is not None:
            attributes_json_path = Path(attributes_json_path)
            if attributes_json_path.exists():
                from graphspar3d.psg3d.uncertainty.pipeline.stage02_attributes import Stage02Attributes
                attributes_by_id = Stage02Attributes.attributes_by_id(
                    Stage02Attributes.load_from_json(attributes_json_path)
                )

        self.load_model()
        objects = self.run_inference(
            masks_data,
            point_map,
            stage2_output_dir,
            (img_H, img_W),
            attributes_by_id=attributes_by_id,
        )
        self.save_outputs(objects, output_dir, str(image_path), point_map.shape)
        self.visualize(objects, image_path, output_dir)
        self.unload_model()
        return objects

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _canonicalize_object_labels(objects: Dict[str, Object3D]) -> None:
        """Normalize labels to one canonical ``<size> <color> <shape>`` per object."""
        from graphspar3d.utils.object_labeling import bbox_area, canonicalize_object_label, validate_canonical_label

        scene_areas = [bbox_area(obj.bbox) for obj in objects.values()]
        for obj in objects.values():
            canonical = canonicalize_object_label(
                obj.label,
                extent=obj.extent,
                bbox=obj.bbox,
                scene_bbox_areas=scene_areas,
            )
            validate_canonical_label(canonical)
            if canonical != obj.label:
                logger.info("  Label normalized: %r → %r", obj.label, canonical)
            obj.label = canonical

    @staticmethod
    def _load_mask(mask_path: Path, target_size: Tuple[int, int]) -> np.ndarray:
        """Load mask PNG and optionally resize to target_size (H, W)."""
        import cv2
        mask = np.array(Image.open(mask_path).convert("L")) > 127
        H_t, W_t = target_size
        if mask.shape != (H_t, W_t):
            mask_u8 = mask.astype(np.uint8) * 255
            mask_u8 = cv2.resize(mask_u8, (W_t, H_t), interpolation=cv2.INTER_NEAREST)
            mask = mask_u8 > 127
        return mask

    @staticmethod
    def _resize_mask(mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize a boolean mask to (H_target, W_target) using nearest-neighbour."""
        import cv2
        H_t, W_t = target_size
        if mask.shape == (H_t, W_t):
            return mask
        mask_u8 = mask.astype(np.uint8) * 255
        mask_u8 = cv2.resize(mask_u8, (W_t, H_t), interpolation=cv2.INTER_NEAREST)
        return mask_u8 > 127

    def _fallback_centroid_2d(
        self,
        bbox: List[float],
        point_map: np.ndarray,
        H_orig: int,
        W_orig: int,
    ) -> Tuple[List[float], List[float]]:
        """
        Estimate centroid from the 2D bbox centre projected to the median
        depth of the point map.  Extent is estimated proportionally.
        """
        H_pm, W_pm = point_map.shape[:2]
        cx_px = (bbox[0] + bbox[2]) / 2.0
        cy_px = (bbox[1] + bbox[3]) / 2.0
        bw_px = bbox[2] - bbox[0]
        bh_px = bbox[3] - bbox[1]

        # Map 2D image coords to point-map coords
        pm_cx = int(cx_px / W_orig * W_pm)
        pm_cy = int(cy_px / H_orig * H_pm)
        pm_cx = max(0, min(W_pm - 1, pm_cx))
        pm_cy = max(0, min(H_pm - 1, pm_cy))

        # Sample a 5×5 patch around the centre
        pad = 2
        patch = point_map[
            max(0, pm_cy - pad): pm_cy + pad + 1,
            max(0, pm_cx - pad): pm_cx + pad + 1,
        ].reshape(-1, 3)
        valid = np.isfinite(patch).all(axis=1)
        patch = patch[valid]

        if len(patch) > 0:
            centroid = patch.mean(axis=0).tolist()
            # Scale bbox to world units using depth ratio
            approx_z = float(centroid[2])
            scale = abs(approx_z) / max(W_orig, H_orig) * 0.5
            extent = [
                bw_px * scale,
                bh_px * scale,
                min(bw_px, bh_px) * scale,
            ]
        else:
            # Last resort: all zeros
            centroid = [0.0, 0.0, 0.0]
            extent = [0.0, 0.0, 0.0]

        return centroid, extent

    @staticmethod
    def load_from_json(json_path: Path) -> dict:
        """Load a previously saved objects_3d.json."""
        json_path = Path(json_path)
        if not json_path.exists():
            raise FileNotFoundError(f"objects_3d.json not found: {json_path}")
        with open(json_path) as f:
            return json.load(f)
