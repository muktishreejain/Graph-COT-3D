"""
Lifted 3D Scene Graph Visualization (Matplotlib only — no Open3D)
=================================================================
Visualization-only module. Reads EXISTING pipeline outputs and renders a
**lifted 3D scene graph** as the primary visualization:

    Segmented Objects  +  Lifted Nodes  +  Relation Edges  +  Labels

This is intentionally NOT a raw VGGT point cloud. SAM2 segmentation provides
the visible object shape (clean contour silhouettes), while VGGT is used only
to lift each object into 3D (world position, depth, height, centroid, extent).

Inputs (already produced by the pipeline; none are modified):
    image            — source RGB image (object pixels for each segment)
    masks.json       — SAM2 masks (per-object mask PNG, bbox, id)  [Stage 2]
    scene_graph.json — nodes (centroid, label, color) + relation edges [Stage 5]

Outputs (ADDED only, written to <run>/visualization/):
    scene_graph_3d.png            — primary hero view
    scene_graph_3d_front.png      — azimuth   0°
    scene_graph_3d_back.png       — azimuth 180°
    scene_graph_3d_left.png       — azimuth -90°
    scene_graph_3d_right.png      — azimuth  90°
    scene_graph_3d_top.png        — elevation 90°
    scene_graph_3d_isometric.png  — elevation 35°, azimuth -45°

Coordinate mapping (plot axes), using VGGT world coordinates only for lifting:
    plot X = world X   (lateral, left → right)
    plot Y = world Z   (depth, near → far)  → side views preserve depth ordering
    plot Z = up        (segmented object billboards stand on the ground plane;
                        graph nodes float in a layer above the scene)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# CLEVR object color palette (matches visualization/visualizer.py).
_CLEVR_HEX = {
    "red": "#FF4444", "green": "#44BB44", "blue": "#4466FF", "yellow": "#EEEE22",
    "purple": "#BB44FF", "cyan": "#22EEFF", "brown": "#AA6622", "gray": "#AAAAAA",
    "unknown": "#DDDDDD",
}

# Display relation names + colors. Pipeline relations are mapped onto the
# requested vocabulary (in_front_of / behind / left_of / right_of /
# overlapping / intersecting).
_RELATION_DISPLAY = {
    "front_of": "in_front_of",
    "in_front_of": "in_front_of",
    "behind": "behind",
    "left_of": "left_of",
    "right_of": "right_of",
    "overlap": "overlapping",
    "overlapping": "overlapping",
    "occluded_by": "intersecting",
    "intersecting": "intersecting",
    "near": "near",
}
_RELATION_HEX = {
    "in_front_of": "#0066FF",
    "behind": "#FF6600",
    "left_of": "#00AA44",
    "right_of": "#CC0033",
    "overlapping": "#FFAA00",
    "intersecting": "#990099",
    "near": "#888888",
}
# Priority when reducing a node pair to a single representative edge.
_RELATION_PRIORITY = ["intersecting", "overlapping", "behind", "in_front_of", "left_of", "right_of", "near"]

# (elev, azim) per named view. Front/back/left/right use a small elevation so
# the lifted graph layer and depth ordering stay legible.
_VIEWS = {
    "front":     (15.0, 0.0),
    "back":      (15.0, 180.0),
    "left":      (15.0, -90.0),
    "right":     (15.0, 90.0),
    "top":       (90.0, -90.0),
    "isometric": (35.0, -45.0),
}
_HERO_VIEW = (24.0, -58.0)


class SceneGraph3DVisualizer:
    """Render a lifted 3D scene graph from existing pipeline outputs."""

    def __init__(
        self,
        contour_simplify: float = 0.008,
        dpi: int = 200,
        figure_size: Tuple[float, float] = (11.0, 9.0),
        draw_ground: bool = True,
    ):
        self.contour_simplify = contour_simplify
        self.dpi = dpi
        self.figure_size = figure_size
        self.draw_ground = draw_ground

        # Populated by build().
        self._objects: List[Dict] = []
        self._edges: List[Dict] = []
        self._bounds: Optional[Dict[str, float]] = None
        self._node_height_fn = None

    # ── public API ──────────────────────────────────────────────────────────

    def run(
        self,
        image_path: Path,
        masks_json: Path,
        scene_graph_json: Path,
        output_dir: Path,
        viz_mode: str = "minimal",
        save_3d_views: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """Build the lifted scene graph and render gated camera views."""
        self.build(image_path, masks_json, scene_graph_json)
        return self.render_all(output_dir, viz_mode=viz_mode, save_3d_views=save_3d_views)

    def build(self, image_path: Path, masks_json: Path, scene_graph_json: Path) -> None:
        """Assemble per-object silhouettes (SAM2 contours) and lifted nodes."""
        image_path = Path(image_path)
        masks_json = Path(masks_json)
        scene_graph_json = Path(scene_graph_json)

        image = np.asarray(Image.open(image_path).convert("RGB"))
        Himg, Wimg = image.shape[:2]

        with open(masks_json) as f:
            masks_payload = json.load(f)
        stage2_dir = masks_json.parent
        mask_index = {m["id"]: m for m in masks_payload.get("masks", [])}

        with open(scene_graph_json) as f:
            graph = json.load(f)
        nodes = graph.get("nodes", [])
        edges_raw = graph.get("edges", [])

        if not nodes:
            raise RuntimeError("scene_graph.json has no nodes to visualize.")

        # World coordinates: plot X = world X, plot Y = world Z (depth).
        cents = np.array([n["centroid"] for n in nodes], dtype=float)
        px = cents[:, 0]
        py = cents[:, 2]
        x_span = max(float(px.max() - px.min()), 1e-3)
        y_span = max(float(py.max() - py.min()), 1e-3)
        span = max(x_span, y_span)

        # Per-object clean silhouette from SAM2 mask contour, scaled by VGGT extent.
        self._objects = []
        max_top = 0.0
        for n in nodes:
            obj_id = n["id"]
            color_name = str(n.get("color", "unknown")).lower()
            node_color = _CLEVR_HEX.get(color_name, _CLEVR_HEX["unknown"])
            cx = float(n["centroid"][0])
            cz = float(n["centroid"][2])
            extent = n.get("extent", [0.1, 0.1, 0.1])
            bbox = n.get("bbox", [0, 0, 0, 0])

            silhouette, fill_rgb, top_z = self._silhouette_from_mask(
                mask_index.get(obj_id),
                stage2_dir,
                image,
                bbox=bbox,
                extent=extent,
                span=span,
            )

            obj = {
                "id": obj_id,
                "label": n.get("label", obj_id),
                "color_name": color_name,
                "node_color": node_color,
                "base": np.array([cx, cz, 0.0]),
                "silhouette": silhouette,   # (M, 2) local [u, v] polygon
                "fill_rgb": fill_rgb,       # mean masked RGB [0, 1]
                "silhouette_top": top_z,
            }
            self._objects.append(obj)
            max_top = max(max_top, top_z)

        # Lifted node layer: float above the tallest object; encode depth in the
        # node height too so side views preserve depth ordering among nodes.
        base_lift = max_top + 0.45 * span
        height_var = 0.5 * span
        z_near, z_far = float(py.min()), float(py.max())
        z_range = max(z_far - z_near, 1e-6)

        for obj in self._objects:
            depth = obj["base"][1]
            depth_norm = (depth - z_near) / z_range
            node_z = base_lift + depth_norm * height_var
            obj["node"] = np.array([obj["base"][0], obj["base"][1], node_z])

        # Reduce relations to one representative edge per unordered node pair.
        self._edges = self._reduce_edges(edges_raw, {o["id"]: o for o in self._objects})

        # Drawing bounds for equal aspect.
        all_z = [0.0] + [o["node"][2] for o in self._objects] + [max_top]
        self._bounds = {
            "xmin": float(px.min()), "xmax": float(px.max()),
            "ymin": float(py.min()), "ymax": float(py.max()),
            "zmin": min(all_z), "zmax": max(all_z),
            "span": span,
        }
        logger.info(
            "  Lifted scene graph: %d silhouettes, %d relation edges",
            len(self._objects), len(self._edges),
        )

    def render_all(
        self,
        output_dir: Path,
        viz_mode: str = "minimal",
        save_3d_views: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        Render 3D scene graph views.

        minimal: only views listed in save_3d_views (default: isometric).
        full: hero view + all six canonical camera angles.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if not self._objects:
            raise RuntimeError("Call build() before render_all().")

        outputs: Dict[str, str] = {}
        if viz_mode.lower() == "full":
            outputs["scene_graph_3d"] = str(
                self._render_view(output_dir / "scene_graph_3d.png", *_HERO_VIEW)
            )
            for name, (elev, azim) in _VIEWS.items():
                out_path = output_dir / f"scene_graph_3d_{name}.png"
                self._render_view(out_path, elev, azim)
                outputs[f"scene_graph_3d_{name}"] = str(out_path)
            return outputs

        views = save_3d_views or ["isometric"]
        for name in views:
            if name not in _VIEWS:
                logger.warning("Unknown 3D view %r — skipping", name)
                continue
            elev, azim = _VIEWS[name]
            fname = "scene_graph_3d.png" if name == "isometric" and len(views) == 1 else f"scene_graph_3d_{name}.png"
            out_path = output_dir / fname
            self._render_view(out_path, elev, azim)
            outputs[f"scene_graph_3d_{name}"] = str(out_path)
        return outputs

    # ── rendering ─────────────────────────────────────────────────────────────

    def _render_view(self, out_path: Path, elev: float, azim: float) -> Path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        fig = plt.figure(figsize=self.figure_size, dpi=self.dpi)
        ax = fig.add_subplot(111, projection="3d")

        b = self._bounds
        if self.draw_ground:
            self._draw_ground(ax, b)

        # Relation edges between lifted nodes (drawn first, behind nodes).
        used_relations = set()
        for e in self._edges:
            a = e["src_node"]
            c = e["dst_node"]
            rel = e["relation"]
            used_relations.add(rel)
            ax.plot(
                [a[0], c[0]], [a[1], c[1]], [a[2], c[2]],
                color=_RELATION_HEX.get(rel, "#888888"),
                linewidth=1.8, alpha=0.85, zorder=4,
            )

        for obj in self._objects:
            self._draw_object(ax, obj)

        ax.set_xlabel("X  (lateral)", fontsize=9)
        ax.set_ylabel("Z  (depth)", fontsize=9)
        ax.set_zlabel("lift", fontsize=9)
        self._set_equal_aspect(ax, b)
        ax.view_init(elev=elev, azim=azim)

        # Relation legend.
        if used_relations:
            handles = [
                Line2D([0], [0], color=_RELATION_HEX[r], lw=2.5, label=r)
                for r in _RELATION_PRIORITY if r in used_relations
            ]
            ax.legend(handles=handles, loc="upper left", fontsize=7,
                      framealpha=0.85, title="relations", title_fontsize=8)

        ax.set_title(
            "Lifted 3D Scene Graph  |  segmented objects + nodes + relations",
            fontsize=11,
        )
        try:
            ax.set_box_aspect(self._box_aspect(b))
        except Exception:
            pass

        fig.savefig(out_path, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Render → %s", out_path.name)
        return out_path

    def _draw_object(self, ax, obj) -> None:
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        base = obj["base"]
        node = obj["node"]
        top_z = obj["silhouette_top"]

        # Clean SAM2 silhouette as a filled upright polygon (not raw points).
        if obj["silhouette"] is not None and len(obj["silhouette"]) >= 3:
            sil = obj["silhouette"]
            verts = [
                [base[0] + sil[i, 0], base[1], sil[i, 1]]
                for i in range(len(sil))
            ]
            poly = Poly3DCollection(
                [verts],
                facecolors=[(*obj["fill_rgb"], 0.92)],
                edgecolors=["#2A2A2A"],
                linewidths=1.2,
                alpha=0.92,
            )
            ax.add_collection3d(poly)

            # Subtle ground footprint for layout clarity (top view).
            footprint = [
                [base[0] + sil[i, 0], base[1], 0.0] for i in range(len(sil))
            ]
            foot_poly = Poly3DCollection(
                [footprint],
                facecolors=[(*obj["fill_rgb"], 0.18)],
                edgecolors=["#888888"],
                linewidths=0.6,
                alpha=0.18,
            )
            ax.add_collection3d(foot_poly)
        else:
            ax.scatter([base[0]], [base[1]], [0.0], c=[obj["node_color"]],
                       s=80, marker="s", edgecolors="black", zorder=2)

        # Stem connecting the silhouette top to its lifted node.
        ax.plot([base[0], node[0]], [base[1], node[1]],
                [top_z, node[2]],
                color="#555555", linestyle="--", linewidth=1.0, alpha=0.7, zorder=3)

        # Lifted node.
        ax.scatter([node[0]], [node[1]], [node[2]], c=[obj["node_color"]],
                   s=140, marker="o", edgecolors="black", linewidths=1.2, zorder=6)

        # Label at the node.
        ax.text(
            node[0], node[1], node[2] + 0.04 * self._bounds["span"],
            f"{obj['id']}: {obj['label']}",
            fontsize=7, ha="center", va="bottom", zorder=7,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
        )

    def _draw_ground(self, ax, b) -> None:
        pad = 0.12 * b["span"]
        xs = [b["xmin"] - pad, b["xmax"] + pad]
        ys = [b["ymin"] - pad, b["ymax"] + pad]
        # Grid lines on the z=0 ground plane.
        for gx in np.linspace(xs[0], xs[1], 6):
            ax.plot([gx, gx], [ys[0], ys[1]], [0, 0],
                    color="#DDDDDD", linewidth=0.6, alpha=0.7, zorder=0)
        for gy in np.linspace(ys[0], ys[1], 6):
            ax.plot([xs[0], xs[1]], [gy, gy], [0, 0],
                    color="#DDDDDD", linewidth=0.6, alpha=0.7, zorder=0)

    # ── geometry helpers ────────────────────────────────────────────────────

    def _silhouette_from_mask(
        self,
        mask_meta,
        stage2_dir: Path,
        image: np.ndarray,
        bbox: List[float],
        extent: List[float],
        span: float,
    ) -> Tuple[Optional[np.ndarray], np.ndarray, float]:
        """
        Build a clean object silhouette from the SAM2 mask outer contour.

        VGGT ``extent`` sets world scale; the mask contour supplies visible shape.
        Returns (local polygon (M,2) as [u_offset, height], mean RGB, top_z).
        """
        import cv2

        fallback_rgb = np.array([0.75, 0.75, 0.75])
        if mask_meta is None:
            return None, fallback_rgb, 0.05

        mask_path = stage2_dir / mask_meta["mask_path"]
        if not mask_path.exists():
            return None, fallback_rgb, 0.05

        Himg, Wimg = image.shape[:2]
        mask = np.asarray(Image.open(mask_path).convert("L")) > 127
        if mask.shape != (Himg, Wimg):
            mask = cv2.resize(
                mask.astype(np.uint8) * 255, (Wimg, Himg),
                interpolation=cv2.INTER_NEAREST,
            ) > 127

        if not mask.any():
            return None, fallback_rgb, 0.05

        # Mean RGB inside the mask (single clean fill colour per object).
        masked_rgb = image[mask].astype(np.float64) / 255.0
        fill_rgb = masked_rgb.mean(axis=0)

        # Largest outer contour → simplified polygon silhouette.
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if not contours:
            return None, fill_rgb, 0.05

        contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
        peri = cv2.arcLength(contour.astype(np.float32), True)
        eps = max(self.contour_simplify * peri, 1.0)
        simplified = cv2.approxPolyDP(contour.astype(np.float32), eps, True)
        if simplified.shape[0] < 3:
            simplified = contour.astype(np.float32)

        xs = simplified[:, 0, 0].astype(np.float64)
        ys = simplified[:, 0, 1].astype(np.float64)

        # Scale contour to VGGT world units using node extent + 2D bbox aspect.
        x1, y1, x2, y2 = [float(v) for v in bbox]
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        ex = max(float(extent[0]), 1e-4)
        ey = max(float(extent[1]), 1e-4)
        scale_x = ex / bw
        scale_z = ey / bh
        if not np.isfinite(scale_x) or scale_x <= 0:
            scale_x = span / float(max(Wimg, 1))
        if not np.isfinite(scale_z) or scale_z <= 0:
            scale_z = scale_x

        x_center = float(xs.mean())
        y_bottom = float(ys.max())
        local_u = (xs - x_center) * scale_x
        local_v = (y_bottom - ys) * scale_z
        silhouette = np.stack([local_u, local_v], axis=1)
        top_z = float(local_v.max()) if local_v.size else 0.05
        return silhouette, fill_rgb, max(top_z, 1e-3)

    def _reduce_edges(self, edges_raw: List[Dict], obj_map: Dict[str, Dict]) -> List[Dict]:
        """
        Collapse all relations between a node pair into ONE display edge (the two
        nodes share endpoints, so multiple lines would overlap). The displayed
        relation is chosen by geometry: contact relations win; otherwise the
        dominant axis (depth vs lateral) decides, with direction from the VGGT
        centroids so behind/in_front_of and left_of/right_of are both expressed.
        """
        families: Dict[Tuple[str, str], set] = {}
        for e in edges_raw:
            s, t = e.get("source"), e.get("target")
            if s not in obj_map or t not in obj_map:
                continue
            rel = _RELATION_DISPLAY.get(e.get("relation", ""), None)
            if rel is None:
                continue
            families.setdefault(tuple(sorted((s, t))), set()).add(rel)

        reduced: List[Dict] = []
        for (a, b), rels in families.items():
            base_a = obj_map[a]["base"]
            base_b = obj_map[b]["base"]
            dx = float(base_b[0] - base_a[0])   # lateral
            dz = float(base_b[1] - base_a[1])   # depth

            if "intersecting" in rels:
                rel = "intersecting"
            elif "overlapping" in rels:
                rel = "overlapping"
            else:
                has_depth = bool(rels & {"behind", "in_front_of"})
                has_lateral = bool(rels & {"left_of", "right_of"})
                prefer_depth = has_depth and (abs(dz) >= abs(dx) or not has_lateral)
                if prefer_depth:
                    # a nearer (smaller depth) than b → a is in_front_of b.
                    rel = "in_front_of" if dz > 0 else "behind"
                elif has_lateral:
                    rel = "left_of" if dx > 0 else "right_of"
                else:
                    rel = next(iter(rels))

            reduced.append({
                "src_node": obj_map[a]["node"],
                "dst_node": obj_map[b]["node"],
                "relation": rel,
            })
        return reduced

    @staticmethod
    def _median_pairwise_distance(pts: np.ndarray) -> float:
        if len(pts) < 2:
            return 0.0
        dists = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dists.append(float(np.linalg.norm(pts[i] - pts[j])))
        return float(np.median(dists)) if dists else 0.0

    @staticmethod
    def _set_equal_aspect(ax, b) -> None:
        pad = 0.15 * b["span"]
        ax.set_xlim(b["xmin"] - pad, b["xmax"] + pad)
        ax.set_ylim(b["ymin"] - pad, b["ymax"] + pad)
        ax.set_zlim(min(0.0, b["zmin"]) - 0.02 * b["span"], b["zmax"] + 0.1 * b["span"])

    @staticmethod
    def _box_aspect(b) -> Tuple[float, float, float]:
        pad = 0.15 * b["span"]
        dx = (b["xmax"] - b["xmin"]) + 2 * pad
        dy = (b["ymax"] - b["ymin"]) + 2 * pad
        dz = (b["zmax"] - min(0.0, b["zmin"])) + 0.12 * b["span"]
        m = max(dx, dy, dz, 1e-6)
        return (dx / m, dy / m, dz / m)


def _priority(rel: str) -> int:
    try:
        return _RELATION_PRIORITY.index(rel)
    except ValueError:
        return len(_RELATION_PRIORITY)
