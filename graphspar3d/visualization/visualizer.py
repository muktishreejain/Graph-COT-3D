"""
Pipeline Visualizer
====================
Provides a unified publication-quality visualization class for all Phase 1 stages.
Each method produces a standalone PNG at 300 DPI suitable for paper figures.

Methods:
    summary_figure()   — 6-panel overview of the entire Phase 1 run
    detections()       — annotated detection boxes (Stage 1)
    masks()            — coloured mask overlay (Stage 2)
    point_map()        — depth-coloured 3D point cloud (Stage 3)
    objects_3d()       — 3D centroid scatter with extent boxes (Stage 4)
    scene_graph()      — graph layout with coloured nodes/edges (Stage 5)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Palette aligned with CLEVR object colors
_CLEVR_HEX = {
    "red":     "#FF4444",
    "green":   "#44BB44",
    "blue":    "#4466FF",
    "yellow":  "#EEEE22",
    "purple":  "#BB44FF",
    "cyan":    "#22EEFF",
    "brown":   "#AA6622",
    "gray":    "#AAAAAA",
    "unknown": "#DDDDDD",
}

_RELATION_HEX = {
    "behind":     "#FF6600",
    "front_of":   "#0066FF",
    "left_of":    "#00AA00",
    "right_of":   "#AA0000",
    "overlap":    "#FFAA00",
    "occluded_by": "#990099",
    "near":       "#888888",
}


class PipelineVisualizer:
    """
    Generates publication-quality figures for all Phase 1 stages.
    All methods are stateless: pass the data, receive the figure path.
    """

    def __init__(self, dpi: int = 300):
        self.dpi = dpi

    # ── Stage 1: Detections ───────────────────────────────────────────────────

    def detections(
        self,
        image_path: Path,
        detections: List[dict],
        output_path: Path,
    ) -> Path:
        """Annotated detection bounding boxes."""
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        image = Image.open(image_path).convert("RGB")
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(image)
        ax.axis("off")

        cmap = plt.get_cmap("tab10")
        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            color = cmap(i % 10)
            rect = mpatches.FancyBboxPatch(
                (x1, y1), x2 - x1, y2 - y1,
                boxstyle="round,pad=2", linewidth=2,
                edgecolor=color, facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                x1 + 4, y1 - 6,
                f"{det['id']} {det['label']} {det['confidence']:.2f}",
                fontsize=8, color=color,
                bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", pad=1),
            )

        ax.set_title(
            f"Stage 1 — Grounding DINO  |  {len(detections)} detections",
            fontsize=12, fontweight="bold"
        )
        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  [Viz] Detections → %s", output_path)
        return output_path

    # ── Stage 2: Masks ────────────────────────────────────────────────────────

    def masks(
        self,
        image_path: Path,
        masks_dir: Path,
        masks_data: List[dict],
        output_path: Path,
    ) -> Path:
        """Coloured mask overlay with confidence scores."""
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        image = np.array(Image.open(image_path).convert("RGB"))
        overlay = image.astype(float).copy()

        cmap = plt.get_cmap("tab10")
        legend_patches = []

        for i, mask_meta in enumerate(masks_data):
            mask_file = Path(masks_dir) / mask_meta["mask_path"]
            if not mask_file.exists():
                continue
            mask = np.array(Image.open(mask_file).convert("L")) > 127
            color = np.array(cmap(i % 10)[:3]) * 255
            mask3 = np.stack([mask] * 3, axis=-1)
            overlay[mask3] = overlay[mask3] * 0.35 + color * 0.65
            legend_patches.append(
                mpatches.Patch(
                    color=cmap(i % 10),
                    label=f"{mask_meta['id']} {mask_meta['label']} "
                          f"(score={mask_meta.get('sam_score', 0):.2f})"
                )
            )

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(overlay.astype(np.uint8))
        ax.axis("off")
        if legend_patches:
            ax.legend(handles=legend_patches, loc="upper right", fontsize=8, framealpha=0.85)
        ax.set_title(
            f"Stage 2 — SAM 2.1  |  {len(masks_data)} masks",
            fontsize=12, fontweight="bold"
        )
        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  [Viz] Masks → %s", output_path)
        return output_path

    # ── Stage 3: Point Map ────────────────────────────────────────────────────

    def point_map(
        self,
        point_map_arr: np.ndarray,
        output_path: Path,
    ) -> Path:
        """Depth-coloured 2D projection of the VGGT point map."""
        import matplotlib.pyplot as plt

        H, W, _ = point_map_arr.shape
        Z = point_map_arr[:, :, 2]
        Z_valid = Z[np.isfinite(Z)]
        if Z_valid.size == 0:
            logger.warning("  [Viz] Point map has no finite values.")
            return Path(output_path)

        z_min, z_max = np.percentile(Z_valid, [2, 98])
        Z_norm = np.clip((Z - z_min) / max(z_max - z_min, 1e-6), 0, 1)
        Z_norm[~np.isfinite(Z)] = 0

        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(Z_norm, cmap="plasma", vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label="Normalised depth (Z)", fraction=0.04)
        ax.set_title(
            f"Stage 3 — VGGT Point Map  |  {H}×{W}",
            fontsize=12, fontweight="bold"
        )
        ax.axis("off")
        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  [Viz] Point map → %s", output_path)
        return output_path

    # ── Stage 4: Objects 3D ───────────────────────────────────────────────────

    def objects_3d(
        self,
        objects: Dict[str, dict],
        output_path: Path,
    ) -> Path:
        """3D centroid scatter with extent boxes."""
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        if not objects:
            logger.warning("  [Viz] No objects to visualize.")
            return Path(output_path)

        cmap = plt.get_cmap("tab10")
        fig = plt.figure(figsize=(11, 8))
        ax = fig.add_subplot(111, projection="3d")

        for i, (obj_id, obj) in enumerate(objects.items()):
            cx, cy, cz = obj["centroid"]
            ex, ey, ez = [v / 2.0 for v in obj.get("extent", [0.05, 0.05, 0.05])]
            color = cmap(i % 10)
            ax.scatter(cx, cy, cz, c=[color], s=250, depthshade=True, zorder=5)
            ax.text(cx, cy, cz + ez + 0.02, f"{obj_id}\n{obj['label']}", fontsize=7)

        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z (depth)")
        ax.set_title(f"Stage 4 — 3D Object Centroids  |  {len(objects)} objects",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  [Viz] Objects 3D → %s", output_path)
        return output_path

    # ── Full summary ──────────────────────────────────────────────────────────

    def summary_figure(
        self,
        image_path: Path,
        detections_json: Path,
        masks_json: Path,
        objects_3d_json: Path,
        scene_graph_json: Path,
        point_map_npz: Path,
        output_path: Path,
    ) -> Path:
        """
        6-panel publication summary figure:
            [original | detections | masks | depth | 3D centroids | graph]
        """
        import json
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(22, 14))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.25)
        axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

        # Panel 0: original
        axes[0].imshow(Image.open(image_path).convert("RGB"))
        axes[0].set_title("Input Image", fontsize=11, fontweight="bold")
        axes[0].axis("off")

        # Panel 1: detections
        with open(detections_json) as f:
            det_data = json.load(f)
        img_det = np.array(Image.open(image_path).convert("RGB"))
        axes[1].imshow(img_det)
        cmap = plt.get_cmap("tab10")
        for i, det in enumerate(det_data["detections"]):
            x1, y1, x2, y2 = det["bbox"]
            rect = mpatches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       linewidth=2, edgecolor=cmap(i % 10), facecolor="none")
            axes[1].add_patch(rect)
            axes[1].text(x1 + 2, y1 - 4, det["label"], fontsize=7, color=cmap(i % 10))
        axes[1].set_title(
            f"Stage 1 — Detection ({det_data['num_detections']} objects)",
            fontsize=11, fontweight="bold"
        )
        axes[1].axis("off")

        # Panel 2: masks
        with open(masks_json) as f:
            mask_data = json.load(f)
        overlay = np.array(Image.open(image_path).convert("RGB")).astype(float)
        masks_parent = Path(masks_json).parent
        for i, m in enumerate(mask_data["masks"]):
            mp = masks_parent / m["mask_path"]
            if mp.exists():
                mask = np.array(Image.open(mp).convert("L")) > 127
                color = np.array(cmap(i % 10)[:3]) * 255
                mask3 = np.stack([mask] * 3, axis=-1)
                overlay[mask3] = overlay[mask3] * 0.35 + color * 0.65
        axes[2].imshow(overlay.astype(np.uint8))
        axes[2].set_title(
            f"Stage 2 — SAM 2.1 Masks ({mask_data['num_masks']} masks)",
            fontsize=11, fontweight="bold"
        )
        axes[2].axis("off")

        # Panel 3: depth map
        pm = np.load(point_map_npz)["point_map"]
        Z = pm[:, :, 2]
        Z_valid = Z[np.isfinite(Z)]
        if Z_valid.size > 0:
            z_min, z_max = np.percentile(Z_valid, [2, 98])
            Z_norm = np.clip((Z - z_min) / max(z_max - z_min, 1e-6), 0, 1)
            Z_norm[~np.isfinite(Z)] = 0
            im = axes[3].imshow(Z_norm, cmap="plasma")
            plt.colorbar(im, ax=axes[3], fraction=0.04, label="depth")
        axes[3].set_title("Stage 3 — VGGT Point Map", fontsize=11, fontweight="bold")
        axes[3].axis("off")

        # Panel 4: 3D centroids
        with open(objects_3d_json) as f:
            obj3d_data = json.load(f)
        ax4 = fig.add_subplot(gs[1, 1], projection="3d")
        axes[4].remove()
        axes[4] = ax4
        for i, (obj_id, obj) in enumerate(obj3d_data["objects"].items()):
            cx, cy, cz = obj["centroid"]
            ax4.scatter(cx, cy, cz, c=[cmap(i % 10)], s=200, depthshade=True)
            ax4.text(cx, cy, cz, f" {obj_id}", fontsize=6)
        ax4.set_xlabel("X", fontsize=7); ax4.set_ylabel("Y", fontsize=7)
        ax4.set_zlabel("Z", fontsize=7)
        ax4.set_title(
            f"Stage 4 — 3D Objects ({obj3d_data['num_objects']})",
            fontsize=11, fontweight="bold"
        )

        # Panel 5: graph image
        with open(scene_graph_json) as f:
            sg_data = json.load(f)
        graph_img_path = Path(scene_graph_json).parent / "graph.png"
        if graph_img_path.exists():
            axes[5].imshow(Image.open(graph_img_path))
        else:
            axes[5].text(0.5, 0.5, "graph.png not found", ha="center", va="center")
        axes[5].set_title(
            f"Stage 5 — Scene Graph ({sg_data['num_nodes']}N, {sg_data['num_edges']}E)",
            fontsize=11, fontweight="bold"
        )
        axes[5].axis("off")

        fig.suptitle("FINAL_FULL_PIPELINE — Phase 1 Summary", fontsize=15, fontweight="bold")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  [Viz] Summary figure → %s", output_path)
        return output_path
