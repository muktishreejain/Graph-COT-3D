"""
Stage 03 — VGGT Point Map Extraction
======================================
Lifts a single image into 3D using VGGT-1B.

Scope restriction (Phase 1):
    ✓  point_map.npz   — (H, W, 3) world-space coordinates
    ✓  vggt_meta.json
    ✗  No mesh generation
    ✗  No surface reconstruction
    ✗  No dense reconstruction
    ✗  No novel view synthesis

Input:  image path
Output: point_map.npz  +  vggt_meta.json  +  point_map_vis.png
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from graphspar3d.musep.models.vggt_adapter import VGGTAdapter

logger = logging.getLogger(__name__)


class Stage03VGGT:
    """
    Orchestrates Stage 3: load VGGT → extract point map → save → visualize → unload.
    """

    def __init__(
        self,
        hf_model_id: str = "facebook/VGGT-1B",
        local_cache: Optional[str] = None,
        dtype: str = "float16",
        image_size: int = 518,
        device: str = "cuda",
    ):
        self._adapter = VGGTAdapter(
            hf_model_id=hf_model_id,
            local_cache=local_cache,
            dtype=dtype,
            image_size=image_size,
            device=device,
        )

    # ── standard API ──────────────────────────────────────────────────────────

    def load_model(self, memory_tracker=None) -> None:
        self._adapter.load_model(memory_tracker=memory_tracker)

    def run_inference(self, image_path: Path) -> np.ndarray:
        """
        Extract the world-space point map for `image_path`.

        Returns:
            point_map: np.ndarray of shape (H, W, 3).
        """
        image_path = Path(image_path)
        logger.info("[Stage 3] Running VGGT on %s …", image_path.name)
        t0 = time.perf_counter()
        point_map = self._adapter.run_inference(image_path)
        elapsed = time.perf_counter() - t0
        logger.info("[Stage 3] Point map shape=%s in %.2f s", point_map.shape, elapsed)
        return point_map

    def save_outputs(
        self,
        point_map: np.ndarray,
        output_dir: Path,
        image_path: Path,
    ) -> Tuple[Path, Path]:
        """
        Save point_map.npz and vggt_meta.json.

        Returns:
            (npz_path, meta_path)
        """
        return self._adapter.save_outputs(point_map, output_dir, str(image_path))

    def visualize(self, point_map: np.ndarray, output_dir: Path) -> Path:
        """Save point_map_vis.png."""
        return self._adapter.visualize(point_map, output_dir)

    def unload_model(self, memory_tracker=None) -> None:
        self._adapter.unload_model(memory_tracker=memory_tracker)

    # ── convenience ───────────────────────────────────────────────────────────

    def run(
        self,
        image_path: Path,
        output_dir: Path,
        keep_model_loaded: bool = False,
        memory_tracker=None,
        skip_visualization: bool = False,
        runtime_profiler=None,
    ) -> np.ndarray:
        """
        Full stage execution.

        Returns:
            point_map np.ndarray (H, W, 3).
        """
        image_path = Path(image_path)
        output_dir = Path(output_dir)

        if runtime_profiler is not None:
            runtime_profiler.start("vggt_load")
        self.load_model(memory_tracker=memory_tracker)
        if runtime_profiler is not None:
            runtime_profiler.end("vggt_load")

        if runtime_profiler is not None:
            runtime_profiler.start("vggt_inference")
        point_map = self.run_inference(image_path)
        if runtime_profiler is not None:
            runtime_profiler.end("vggt_inference", shape=list(point_map.shape))

        self.save_outputs(point_map, output_dir, image_path)
        self.unload_model(memory_tracker=memory_tracker)
        if not skip_visualization:
            self.visualize(point_map, output_dir)

        return point_map

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def load_from_npz(npz_path: Path) -> np.ndarray:
        """Load a previously saved point_map.npz and return the (H, W, 3) array."""
        npz_path = Path(npz_path)
        if not npz_path.exists():
            raise FileNotFoundError(f"point_map.npz not found: {npz_path}")
        data = np.load(npz_path)
        if "point_map" not in data:
            raise KeyError(f"'point_map' key missing in {npz_path}. Keys: {list(data.keys())}")
        return data["point_map"]

    @staticmethod
    def load_meta(meta_path: Path) -> dict:
        meta_path = Path(meta_path)
        with open(meta_path) as f:
            return json.load(f)
