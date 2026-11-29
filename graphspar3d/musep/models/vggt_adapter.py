"""
VGGT Adapter — Stage 3 (Single-View Geometry / Point Map)
==========================================================
VGGT (Visual Geometry Grounded Transformer, CVPR 2025 Best Paper) is used
ONLY for point-map generation from a single image.

NOT implemented:
    ✗ Dense mesh reconstruction
    ✗ Surface reconstruction
    ✗ Novel view synthesis / NeRF
    ✗ Multi-frame tracking (single frame only)

Primary backend: facebook/VGGT-1B from HuggingFace + external/VGGT source
Dtype:           float16 (mandatory on RTX 40-series — bfloat16 silently
                 falls back to float32 and causes OOM)

Output:
    point_map.npz   — numpy archive with key "point_map" of shape (H, W, 3)
    vggt_meta.json  — shape, dtype, input image path, VGGT model id
"""

from __future__ import annotations
from graphspar3d.paths import PROJECT_ROOT

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VGGTAdapter:
    """
    Loads VGGT-1B and extracts the 3D world-space point map for a single image.
    """

    def __init__(
        self,
        hf_model_id: str = "facebook/VGGT-1B",
        local_cache: Optional[str] = None,
        dtype: str = "float16",
        image_size: int = 518,
        device: str = "cuda",
    ):
        self.hf_model_id = hf_model_id
        self.local_cache = local_cache
        self.dtype = dtype
        self.image_size = image_size
        self.device = device

        self._model = None
        self._preprocess_fn = None   # load_and_preprocess_images from vggt
        self._autocast_dtype = None
        self._torch_device = None
        self._use_autocast = False

    def _resolve_device(self):
        """Return a concrete torch.device for the requested runtime device."""
        import torch

        if self._torch_device is not None:
            return self._torch_device
        req = str(self.device)
        if req.startswith("cuda") and torch.cuda.is_available():
            self._torch_device = torch.device(req if ":" in req else "cuda")
        else:
            self._torch_device = torch.device("cpu")
        return self._torch_device

    # ── public API ────────────────────────────────────────────────────────────

    def load_model(self, memory_tracker=None) -> None:
        from graphspar3d.utils.model_load_tracker import record_model_load, record_model_load_complete
        t0 = record_model_load("VGGT")
        import torch
        from graphspar3d.utils.gpu_memory import log_memory, release_gpu_memory

        logger.info("[Stage 3] Loading VGGT (%s) …", self.hf_model_id)
        release_gpu_memory("pre_vggt_load")
        if memory_tracker is not None:
            memory_tracker.before_load("VGGT")
        else:
            log_memory("before_load_VGGT")

        self._ensure_vggt_importable()

        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images

        if self.dtype == "bfloat16":
            self._autocast_dtype = torch.bfloat16
        elif self.dtype == "float16":
            self._autocast_dtype = torch.float16
        else:
            cap = torch.cuda.get_device_capability() if self.device.startswith("cuda") else (0, 0)
            self._autocast_dtype = torch.bfloat16 if cap[0] >= 8 else torch.float16

        device = self._resolve_device()
        cache_dir = str(Path(self.local_cache)) if self.local_cache else None
        local_only = cache_dir is not None
        ckpt_path = self._resolve_checkpoint_path(cache_dir, local_only)
        if ckpt_path is not None:
            logger.info("  VGGT checkpoint: %s (%.2f GB)", ckpt_path, ckpt_path.stat().st_size / (1024 ** 3))

        # Load weights on CPU first; move to GPU after any dtype cast.
        self._model = VGGT.from_pretrained(
            self.hf_model_id,
            cache_dir=cache_dir,
            local_files_only=local_only,
            map_location="cpu",
        )
        release_gpu_memory("post_vggt_weights")

        # Keep fp32 weights on GPU: VGGT heads run with autocast(enabled=False) and
        # pass the original float32 image tensor — half weights cause dtype mismatches.
        self._model = self._model.to(device)
        self._model.eval()
        self._use_autocast = device.type == "cuda"
        self._preprocess_fn = load_and_preprocess_images

        param = next(self._model.parameters())
        vram_mb = (
            round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
            if param.device.type == "cuda"
            else 0.0
        )
        logger.info(
            "  ✓ VGGT-1B on %s (weights=%s, autocast=%s, VRAM alloc=%.1f MB)",
            param.device,
            param.dtype,
            self._autocast_dtype if self._use_autocast else "disabled",
            vram_mb,
        )

        if memory_tracker is not None:
            memory_tracker.after_load("VGGT")
        else:
            log_memory("after_load_VGGT")
        record_model_load_complete("VGGT", t0)

    def run_inference(self, image_path: Path) -> np.ndarray:
        """
        Run VGGT on a single image and return the world-space point map.

        Args:
            image_path: Path to the input image.

        Returns:
            point_map: np.ndarray of shape (H, W, 3), float32, world coordinates.

        Raises:
            RuntimeError: if the model is not loaded or inference fails.
        """
        import torch

        if self._model is None:
            raise RuntimeError("Call load_model() before run_inference().")

        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        logger.info("[Stage 3] Running VGGT on %s …", image_path.name)

        # Preprocess: returns tensor (S, 3, H, W), S=1 for single image
        images_t = self._preprocess_fn([str(image_path)])
        param = next(self._model.parameters())
        images_t = images_t.to(device=param.device, dtype=torch.float32)

        with torch.no_grad():
            if self._use_autocast:
                with torch.amp.autocast(device_type="cuda", dtype=self._autocast_dtype):
                    predictions = self._model(images_t)
            else:
                predictions = self._model(images_t)

        point_map = self._extract_point_map(predictions)
        if point_map.ndim != 3 or point_map.shape[-1] != 3:
            raise RuntimeError(
                f"VGGT point map normalization failed: expected (H, W, 3), got {point_map.shape}"
            )
        logger.info("  ✓ Point map extracted: shape=%s", point_map.shape)
        return point_map

    def save_outputs(
        self,
        point_map: np.ndarray,
        output_dir: Path,
        image_path: str,
    ) -> Tuple[Path, Path]:
        """
        Save point_map.npz and vggt_meta.json.

        Returns:
            (npz_path, meta_path)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        npz_path = output_dir / "point_map.npz"
        np.savez_compressed(npz_path, point_map=point_map.astype(np.float32))

        meta = {
            "image_path": str(image_path),
            "point_map_shape": list(point_map.shape),
            "dtype": "float32",
            "model": self.hf_model_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        meta_path = output_dir / "vggt_meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        logger.info("  Saved → %s (shape=%s)", npz_path, point_map.shape)
        return npz_path, meta_path

    def visualize(self, point_map: np.ndarray, output_dir: Path) -> Path:
        """
        Save a depth-colored scatter / image of the point map.

        Uses the Z channel (depth) to colour the 2D projection.
        """
        import matplotlib.pyplot as plt

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        H, W, _ = point_map.shape
        Z = point_map[:, :, 2]  # depth channel

        # Normalise depth for display; handle degenerate constant maps
        Z_valid = Z[np.isfinite(Z)]
        if Z_valid.size == 0:
            logger.warning("  Point map has no finite depth values — skipping visualisation.")
            return output_dir / "point_map_vis.png"

        z_min, z_max = np.percentile(Z_valid, [2, 98])
        Z_norm = np.clip((Z - z_min) / max(z_max - z_min, 1e-6), 0, 1)
        Z_norm[~np.isfinite(Z)] = 0.0

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Left: depth map as image
        im = axes[0].imshow(Z_norm, cmap="plasma")
        plt.colorbar(im, ax=axes[0], label="Normalised depth")
        axes[0].set_title("VGGT Point Map — Depth (Z)")
        axes[0].axis("off")

        # Right: XY scatter coloured by Z
        step = max(1, H * W // 20_000)
        pts = point_map.reshape(-1, 3)[::step]
        valid = np.isfinite(pts).all(axis=1)
        pts = pts[valid]
        z_col = (pts[:, 2] - z_min) / max(z_max - z_min, 1e-6)
        axes[1].scatter(pts[:, 0], pts[:, 1], c=z_col, cmap="plasma", s=0.5, alpha=0.5)
        axes[1].set_title("XY Projection (colour = depth)")
        axes[1].set_aspect("equal")
        axes[1].invert_yaxis()

        plt.suptitle(f"VGGT-1B Point Map  |  shape {H}×{W}", fontsize=12)
        plt.tight_layout()

        out_path = output_dir / "point_map_vis.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Visualization → %s", out_path)
        return out_path

    def unload_model(self, memory_tracker=None) -> None:
        """Release GPU memory."""
        from graphspar3d.utils.model_load_tracker import record_model_unload
        record_model_unload("VGGT")
        self._model = None
        self._preprocess_fn = None
        self._use_autocast = False
        from graphspar3d.utils.gpu_memory import release_gpu_memory

        snap = release_gpu_memory("VGGT unload")
        if memory_tracker is not None:
            memory_tracker.after_unload("VGGT")
        logger.info("[Stage 3] VGGT unloaded — CUDA cache cleared.")
        return snap

    # ── internals ─────────────────────────────────────────────────────────────

    def _resolve_checkpoint_path(self, cache_dir: Optional[str], local_only: bool) -> Optional[Path]:
        """Locate local safetensors for logging and size audit."""
        if not cache_dir:
            return None
        root = Path(cache_dir)
        candidates = sorted(root.rglob("model.safetensors"))
        return candidates[0] if candidates else None

    def _ensure_vggt_importable(self) -> None:
        """Add external/VGGT to sys.path if the vggt package is not installed."""
        try:
            import vggt  # noqa: F401
            return
        except ImportError:
            pass

        project_root = PROJECT_ROOT
        vggt_path = project_root / "external" / "VGGT"
        if vggt_path.exists():
            if str(vggt_path) not in sys.path:
                sys.path.insert(0, str(vggt_path))
            try:
                import vggt  # noqa: F401
                logger.info("  VGGT imported from external/VGGT")
                return
            except ImportError:
                pass

        raise ImportError(
            "VGGT package not found.\n"
            "  Option A: pip install -e external/VGGT  (after cloning)\n"
            "  Option B: Run python tools/setup/clone_external.py --install first"
        )

    def _extract_point_map(self, predictions: Dict[str, Any]) -> np.ndarray:
        """
        Extract the world-space point map from VGGT output dict.
        VGGT may use different key names across versions — try all known variants.
        """
        import torch

        # Preferred key order when available.
        candidate_keys = ["world_points", "point_maps", "points3d", "point_map"]
        for key in candidate_keys:
            if key in predictions:
                pm = self._normalise_point_map_tensor(predictions[key], key_path=key)
                if pm is not None:
                    logger.debug("  Point map extracted from preferred key '%s'", key)
                    return pm

        # Recursive search through nested dict/list structures.
        candidates: list[tuple[str, np.ndarray]] = []
        for key_path, value in self._walk_nested_predictions(predictions, key_path="predictions"):
            if isinstance(value, torch.Tensor):
                pm = self._normalise_point_map_tensor(value, key_path=key_path)
                if pm is not None:
                    candidates.append((key_path, pm))

        if not candidates:
            raise KeyError(
                "Could not find a valid (H, W, 3) point map in VGGT predictions. "
                f"Top-level keys: {list(predictions.keys())}"
            )

        # Choose the candidate with the largest spatial area.
        best_key, best_pm = max(candidates, key=lambda item: item[1].shape[0] * item[1].shape[1])
        logger.warning("  Using heuristic point-map key '%s' with shape %s", best_key, best_pm.shape)
        return best_pm

    def _walk_nested_predictions(self, obj: Any, key_path: str) -> Iterable[tuple[str, Any]]:
        if isinstance(obj, dict):
            for k, v in obj.items():
                child_path = f"{key_path}.{k}"
                yield (child_path, v)
                yield from self._walk_nested_predictions(v, child_path)
        elif isinstance(obj, (list, tuple)):
            for idx, v in enumerate(obj):
                child_path = f"{key_path}[{idx}]"
                yield (child_path, v)
                yield from self._walk_nested_predictions(v, child_path)

    def _normalise_point_map_tensor(self, tensor: Any, key_path: str) -> Optional[np.ndarray]:
        """
        Convert arbitrary VGGT tensor layouts to a strict (H, W, 3) float32 array.

        Supported layouts include:
          - (H, W, 3)
          - (1, H, W, 3)
          - (S, H, W, 3)            -> first frame
          - (1, 1, H, W, 3)         -> first batch/frame
          - (1, 3, H, W)            -> channel-first -> transpose
          - (1, S, 3, H, W)         -> first batch/frame, transpose
        """
        import torch

        if not isinstance(tensor, torch.Tensor):
            return None

        arr = tensor.detach().float().cpu().numpy()

        # Remove trivial leading singleton dimensions.
        while arr.ndim > 3 and arr.shape[0] == 1:
            arr = arr[0]

        # Handle 5D/4D layouts by selecting the first frame if needed.
        if arr.ndim == 5:
            # Example: (S, H, W, 3, ?) is not expected; reduce conservatively.
            arr = arr[0]
        if arr.ndim == 4:
            if arr.shape[-1] == 3:
                # (S, H, W, 3) -> first frame
                arr = arr[0]
            elif arr.shape[1] == 3:
                # (S, 3, H, W) -> first frame then transpose
                arr = np.transpose(arr[0], (1, 2, 0))
            elif arr.shape[0] == 3:
                # (3, H, W, S) uncommon; pick first sample on trailing dim if needed
                arr = np.transpose(arr[:, :, :, 0], (1, 2, 0))
            else:
                return None

        # Convert channel-first 3D map to channel-last.
        if arr.ndim == 3 and arr.shape[-1] != 3 and arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))

        if arr.ndim != 3 or arr.shape[-1] != 3:
            return None

        if arr.shape[0] < 2 or arr.shape[1] < 2:
            return None

        arr = arr.astype(np.float32)
        return arr
