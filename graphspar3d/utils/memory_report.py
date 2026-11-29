"""Runtime memory snapshots for pipeline diagnostics."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Optional

from graphspar3d.utils.gpu_memory import memory_snapshot, release_gpu_memory


def snapshot(stage: str = "unknown", extra: Optional[dict] = None) -> dict:
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stage": stage,
        "platform": platform.platform(),
    }
    report.update(memory_snapshot(stage))
    if extra:
        report.update(extra)
    return report


def write_memory_report(path: Path, stage: str = "unknown", extra: Optional[dict] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot(stage, extra), indent=2), encoding="utf-8")
    return path


class MemoryTracker:
    """Accumulates before/after load/unload snapshots for every pipeline stage."""

    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self._peak_ram_gb = 0.0
        self._peak_vram_mb = 0.0

    def _track_peak(self, snap: dict) -> None:
        ram = float(snap.get("ram_used_gb", 0.0))
        vram = float(snap.get("vram_allocated_mb", 0.0))
        if ram > self._peak_ram_gb:
            self._peak_ram_gb = ram
        if vram > self._peak_vram_mb:
            self._peak_vram_mb = vram

    def record(self, event: str, model: str = "", extra: Optional[dict] = None) -> dict:
        snap = snapshot(event, extra={"model": model} if model else None)
        if extra:
            snap.update(extra)
        self._track_peak(snap)
        self.events.append(snap)
        return snap

    def before_load(self, model: str) -> dict:
        return self.record(f"before_load_{model}", model=model)

    def after_load(self, model: str) -> dict:
        return self.record(f"after_load_{model}", model=model)

    def after_unload(self, model: str) -> dict:
        snap = release_gpu_memory(f"after_unload_{model}")
        entry = snapshot(f"after_unload_{model}", extra={"model": model})
        entry.update(snap)
        self._track_peak(entry)
        self.events.append(entry)
        return entry

    def between_stages(self, stage: str) -> dict:
        snap = release_gpu_memory(f"between_stages_{stage}")
        entry = snapshot(f"between_stages_{stage}")
        entry.update(snap)
        self._track_peak(entry)
        self.events.append(entry)
        return entry

    @property
    def peak_ram_gb(self) -> float:
        return round(self._peak_ram_gb, 2)

    @property
    def peak_vram_mb(self) -> float:
        return round(self._peak_vram_mb, 1)

    def to_dict(self) -> dict:
        return {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "platform": platform.platform(),
            "peak_ram_gb": self.peak_ram_gb,
            "peak_vram_mb": self.peak_vram_mb,
            "events": self.events,
        }

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path
