"""Track model load/unload events within a single Python process."""

from __future__ import annotations

import inspect
import threading
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional

from graphspar3d.utils.gpu_memory import memory_snapshot

_lock = threading.Lock()
_load_counts: Counter = Counter()
_load_sites: Dict[str, List[str]] = defaultdict(list)
_active: Dict[str, int] = Counter()
_load_durations_s: Dict[str, List[float]] = defaultdict(list)
_load_memory: Dict[str, List[dict]] = defaultdict(list)


def record_model_load(model: str, source: Optional[str] = None) -> float:
    """Record load start; returns monotonic timestamp for duration pairing."""
    if source is None:
        frame = inspect.stack()[1]
        source = f"{frame.filename}:{frame.lineno}"
    with _lock:
        _load_counts[model] += 1
        _load_sites[model].append(source)
        _active[model] += 1
    return time.perf_counter()


def record_model_load_complete(model: str, t_start: float) -> None:
    """Record load duration and VRAM snapshot after weights are on device."""
    duration = round(time.perf_counter() - t_start, 3)
    snap = memory_snapshot(f"after_load_{model}")
    with _lock:
        _load_durations_s[model].append(duration)
        _load_memory[model].append({
            "duration_s": duration,
            "vram_allocated_mb": snap.get("vram_allocated_mb"),
            "vram_reserved_mb": snap.get("vram_reserved_mb"),
            "ram_used_gb": snap.get("ram_used_gb"),
        })


def record_model_unload(model: str) -> None:
    with _lock:
        if _active[model] > 0:
            _active[model] -= 1


def reset_model_load_tracker() -> None:
    with _lock:
        _load_counts.clear()
        _load_sites.clear()
        _active.clear()
        _load_durations_s.clear()
        _load_memory.clear()


def model_load_report() -> dict:
    with _lock:
        models = {}
        for name in sorted(set(_load_counts) | set(_load_durations_s)):
            durations = _load_durations_s.get(name, [])
            mem = _load_memory.get(name, [])
            models[name] = {
                "load_count": _load_counts.get(name, 0),
                "load_sites": _load_sites.get(name, []),
                "load_durations_s": durations,
                "total_load_s": round(sum(durations), 3) if durations else 0.0,
                "memory_at_load": mem,
                "active_on_gpu": _active.get(name, 0),
            }
        return {
            "models": models,
            "load_counts": dict(_load_counts),
            "active_on_gpu": dict(_active),
            "load_sites": {k: v for k, v in _load_sites.items()},
        }
