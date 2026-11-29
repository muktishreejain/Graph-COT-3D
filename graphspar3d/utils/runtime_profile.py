"""Pipeline runtime profiler — phase timing, memory, model loads."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from graphspar3d.utils.gpu_memory import memory_snapshot
from graphspar3d.utils.model_load_tracker import model_load_report, reset_model_load_tracker


class RuntimeProfiler:
    """Accumulates per-phase timings and memory snapshots."""

    def __init__(self, label: str = "pipeline") -> None:
        self.label = label
        self._t0 = time.perf_counter()
        self._phase_starts: Dict[str, float] = {}
        self.phases: List[dict] = []
        self.process_info: dict = {}
        reset_model_load_tracker()

    def mark_process_info(self) -> None:
        self.process_info = {
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "python": os.environ.get("CONDA_DEFAULT_ENV", "unknown"),
        }

    def start(self, name: str) -> None:
        self._phase_starts[name] = time.perf_counter()

    def end(self, name: str, *, extra: Optional[dict] = None, **kwargs) -> dict:
        t_end = time.perf_counter()
        t_start = self._phase_starts.pop(name, self._t0)
        duration = round(t_end - t_start, 3)
        snap = memory_snapshot(name)
        entry = {
            "phase": name,
            "start_offset_s": round(t_start - self._t0, 3),
            "duration_s": duration,
            **snap,
        }
        merged = dict(extra or {})
        merged.update(kwargs)
        if merged:
            entry.update(merged)
        self.phases.append(entry)
        return entry

    def elapsed_s(self) -> float:
        return round(time.perf_counter() - self._t0, 3)

    def to_profile_dict(self) -> dict:
        by_name = {p["phase"]: p["duration_s"] for p in self.phases}
        ranked = sorted(self.phases, key=lambda p: p.get("duration_s", 0), reverse=True)
        return {
            "label": self.label,
            "total_s": self.elapsed_s(),
            "phases": self.phases,
            "phase_durations": by_name,
            "phases_ranked_slowest_first": [
                {"phase": p["phase"], "duration_s": p["duration_s"]} for p in ranked
            ],
            "model_loads": model_load_report(),
            "process": self.process_info,
        }

    def write(self, debug_dir: Path) -> None:
        debug_dir = Path(debug_dir)
        debug_dir.mkdir(parents=True, exist_ok=True)
        profile = self.to_profile_dict()
        (debug_dir / "runtime_profile.json").write_text(
            json.dumps(profile, indent=2), encoding="utf-8",
        )
        memory = {
            "phases": [
                {k: p[k] for k in p if k.startswith(("phase", "duration", "ram_", "vram_", "stage"))}
                for p in self.phases
            ],
            "peak_vram_mb": max(
                (float(p.get("vram_allocated_mb", 0)) for p in self.phases),
                default=0.0,
            ),
            "peak_ram_gb": max(
                (float(p.get("ram_used_gb", 0)) for p in self.phases),
                default=0.0,
            ),
        }
        (debug_dir / "memory_profile.json").write_text(
            json.dumps(memory, indent=2), encoding="utf-8",
        )
        loads = profile["model_loads"]
        (debug_dir / "model_load_report.json").write_text(
            json.dumps(loads, indent=2), encoding="utf-8",
        )
        self._write_process_tree(debug_dir / "process_tree.txt")

    @staticmethod
    def _write_process_tree(out_path: Path) -> None:
        import os
        import subprocess

        lines = [
            f"Captured at {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Gate PID={os.getpid()} PPID={os.getppid()}",
            "",
            "=== Python processes (gate_perception run) ===",
            "",
        ]
        try:
            r = subprocess.run(
                [
                    "powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
                    "ForEach-Object { "
                    "'Parent PID: ' + $_.ParentProcessId + "
                    "' | PID: ' + $_.ProcessId + "
                    "' | Command: ' + $_.CommandLine "
                    "}",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            body = r.stdout.strip() or r.stderr.strip() or "(no python.exe processes found)"
            lines.append(body)
        except Exception as exc:
            lines.append(f"process tree capture failed: {exc}")
        lines.extend([
            "",
            "=== Analysis ===",
            "",
            "gate_perception.py runs in a SINGLE Python process (direct import of main.run_pipeline).",
            "It does NOT spawn subprocess workers or ProcessPoolExecutor.",
            "Multiple python.exe instances during a gate run typically come from:",
            "  - Other eval jobs (tools/eval/evaluate_clevr_questions.py --workers N)",
            "  - IDE / conda / background agents",
            "  - profile_gate.py wrapper (spawns one child for comparison runs only)",
        ])
        out_path.write_text("\n".join(lines), encoding="utf-8")
