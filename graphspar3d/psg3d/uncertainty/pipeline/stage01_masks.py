"""Stage 01 — SAM 2.1 automatic mask generation (object discovery)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from PIL import Image

from graphspar3d.pipeline_io.output_manager import OutputManager
from graphspar3d.musep.models.sam2_amg import AmgMask, Sam2AmgDiscovery

logger = logging.getLogger(__name__)


class Stage01Masks:
    """Discover objects via SAM2 AMG — no detector."""

    def __init__(
        self,
        checkpoint: str,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
        points_per_side: int = 24,
        device: str = "cuda",
        **amg_kwargs,
    ):
        self._amg = Sam2AmgDiscovery(
            checkpoint=checkpoint,
            model_cfg=model_cfg,
            points_per_side=points_per_side,
            device=device,
            **amg_kwargs,
        )

    def run(
        self,
        image_path: Path,
        out: OutputManager,
        memory_tracker=None,
        *,
        skip_visualization: bool = False,
        runtime_profiler=None,
    ) -> List[AmgMask]:
        from graphspar3d.utils.gpu_memory import log_memory

        def _pstart(name: str) -> None:
            if runtime_profiler is not None:
                runtime_profiler.start(name)

        def _pend(name: str, **extra) -> None:
            if runtime_profiler is not None:
                runtime_profiler.end(name, extra=extra)

        image_path = Path(image_path)
        image = Image.open(image_path).convert("RGB")

        if memory_tracker is not None:
            memory_tracker.before_load("SAM2")
        else:
            log_memory("before_load_SAM2")
        _pstart("sam2_load")
        self._amg.load_model()
        _pend("sam2_load")
        if memory_tracker is not None:
            memory_tracker.after_load("SAM2")
        else:
            log_memory("after_load_SAM2")

        _pstart("sam2_inference")
        masks = self._amg.discover(image)
        _pend("sam2_inference", num_masks=len(masks))
        self._amg.save_outputs(masks, image, out.masks_dir, str(image_path))
        if not skip_visualization:
            self._amg.visualize(image, masks, out.masks_dir, overlay_path=out.mask_overlay_png)
        self._amg.unload_model()
        if memory_tracker is not None:
            memory_tracker.after_unload("SAM2")
        return masks

    def refine_with_pointmap(
        self,
        masks: List[AmgMask],
        image_path: Path,
        point_map,
        out: OutputManager,
        *,
        skip_visualization: bool = False,
        runtime_profiler=None,
    ) -> List[AmgMask]:
        """Depth-cluster mask split using VGGT point map (before attribute classification)."""
        if runtime_profiler is not None:
            runtime_profiler.start("sam2_depth_refine")
        image_path = Path(image_path)
        image = Image.open(image_path).convert("RGB")
        refined = self._amg.refine_masks_with_pointmap(masks, image, point_map)
        if len(refined) != len(masks):
            self._amg.save_outputs(refined, image, out.masks_dir, str(image_path))
            if not skip_visualization:
                self._amg.visualize(image, refined, out.masks_dir, overlay_path=out.mask_overlay_png)
        if runtime_profiler is not None:
            runtime_profiler.end(
                "sam2_depth_refine",
                masks_before=len(masks),
                masks_after=len(refined),
                sam2_reloaded=False,
            )
        return refined
