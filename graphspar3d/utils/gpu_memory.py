"""GPU/RAM release helpers and stage memory logging."""

from __future__ import annotations

import gc
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def release_gpu_memory(label: str = "") -> dict:
    """
    Force Python GC and clear CUDA allocator caches.

    Returns a small dict with post-release RAM/VRAM snapshot.
    """
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass

    snap = memory_snapshot(label or "after_release")
    if label:
        logger.info(
            "[Memory] %s — RAM used %.2f GB, VRAM alloc %.1f MB, VRAM reserved %.1f MB",
            label,
            snap.get("ram_used_gb", 0.0),
            snap.get("vram_allocated_mb", 0.0),
            snap.get("vram_reserved_mb", 0.0),
        )
    return snap


def memory_snapshot(stage: str = "unknown") -> dict:
    """Lightweight RAM/VRAM reading for logging and reports."""
    out = {"stage": stage}

    try:
        import psutil

        vm = psutil.virtual_memory()
        out["ram_total_gb"] = round(vm.total / (1024 ** 3), 2)
        out["ram_available_gb"] = round(vm.available / (1024 ** 3), 2)
        out["ram_used_gb"] = round((vm.total - vm.available) / (1024 ** 3), 2)
        out["ram_used_percent"] = vm.percent
        swap = psutil.swap_memory()
        out["swap_total_gb"] = round(swap.total / (1024 ** 3), 2)
        out["swap_used_gb"] = round(swap.used / (1024 ** 3), 2)
        out["swap_used_percent"] = swap.percent
    except ImportError:
        out["ram_note"] = "psutil not installed"

    try:
        import torch

        if torch.cuda.is_available():
            out["vram_allocated_mb"] = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
            out["vram_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024 ** 2), 1)
            out["vram_max_allocated_mb"] = round(
                torch.cuda.max_memory_allocated() / (1024 ** 2), 1
            )
    except ImportError:
        pass

    return out


def log_memory(stage: str, log: Optional[logging.Logger] = None) -> dict:
    """Log and return a memory snapshot for *stage*."""
    snap = memory_snapshot(stage)
    lg = log or logger
    lg.info(
        "[Memory] %s — RAM %.2f/%.2f GB (%.0f%%), VRAM alloc %.1f MB reserved %.1f MB",
        stage,
        snap.get("ram_used_gb", 0.0),
        snap.get("ram_total_gb", 0.0),
        snap.get("ram_used_percent", 0.0),
        snap.get("vram_allocated_mb", 0.0),
        snap.get("vram_reserved_mb", 0.0),
    )
    return snap
