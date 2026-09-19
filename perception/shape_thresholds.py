"""Calibrated extent thresholds for shape arbitration (CLEVR GT Monte Carlo)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _z_xy_axis_ratio(extent: Sequence[float]) -> float:
    e = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(e) < 3:
        return 1.0
    return e[2] / ((e[0] + e[1]) / 2.0 + 1e-6)


def _is_z_collapsed(extent: Sequence[float], z_collapsed_max: float) -> bool:
    e = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(e) < 3 or e[2] > min(e[0], e[1]):
        return False
    return e[2] / ((e[0] + e[1]) / 2.0 + 1e-6) < z_collapsed_max
DEFAULT_THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "shape_geometry_thresholds.json"

CLEVR_RADIUS = {"small": 0.175, "large": 0.35}


@dataclass
class ShapeGeometryThresholds:
    """Decision boundaries for extent-based shape hints (calibrated on CLEVR GT)."""

    z_collapsed_max: float = 0.38
    cylinder_min_z_xy: float = 1.25
    sphere_z_xy_min: float = 0.72
    sphere_z_xy_max: float = 1.28
    strong_classifier_margin: float = 0.50
    strong_classifier_confidence: float = 0.80
    ambiguous_margin: float = 0.18
    reliable_margin: float = 0.20
    rescue_margin: float = 0.12
    min_geom_reliability_override: float = 0.85
    min_geom_reliability_rescue: float = 0.85
    n_calibration_samples: int = 0
    calibration_source: str = "default"

    @classmethod
    def from_dict(cls, data: dict) -> "ShapeGeometryThresholds":
        fields = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in fields})

    def to_dict(self) -> dict:
        return asdict(self)


def load_shape_thresholds(path: Path | None = None) -> ShapeGeometryThresholds:
    path = path or DEFAULT_THRESHOLDS_PATH
    if path.exists():
        return ShapeGeometryThresholds.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return ShapeGeometryThresholds()


def save_shape_thresholds(thresholds: ShapeGeometryThresholds, path: Path | None = None) -> Path:
    path = path or DEFAULT_THRESHOLDS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(thresholds.to_dict(), indent=2), encoding="utf-8")
    return path


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    v /= np.linalg.norm(v) + 1e-8
    angle = rng.uniform(0, 2 * np.pi)
    K = np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def _nominal_corners(shape: str, size: str) -> np.ndarray:
    r = CLEVR_RADIUS[size]
    if shape == "cube":
        s = 2 * r
        half = s / 2
        corners = np.array(
            [[sx, sy, sz] for sx in (-half, half) for sy in (-half, half) for sz in (-half, half)],
            dtype=np.float64,
        )
    elif shape == "sphere":
        rng = np.random.default_rng(0)
        dirs = rng.normal(size=(256, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        corners = dirs * r
    else:  # cylinder
        h = 2 * r
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        ring = np.stack([r * np.cos(theta), r * np.sin(theta), np.zeros_like(theta)], axis=1)
        corners = np.vstack([ring + [0, 0, h / 2], ring + [0, 0, -h / 2]])
    return corners


def _aabb_extent(corners: np.ndarray, rot: np.ndarray) -> np.ndarray:
    rotated = corners @ rot.T
    mins = rotated.min(axis=0)
    maxs = rotated.max(axis=0)
    return (maxs - mins).tolist()


def calibrate_from_clevr_nominal(
    *,
    samples_per_class: int = 400,
    seed: int = 42,
) -> tuple[ShapeGeometryThresholds, Dict[str, List[float]]]:
    """
    Monte Carlo axis-aligned extents from CLEVR nominal sizes + random rotations.

    Returns calibrated thresholds and per-GT-shape z_xy distributions.
    """
    rng = np.random.default_rng(seed)
    per_shape: Dict[str, List[float]] = {"cube": [], "sphere": [], "cylinder": []}
    healthy_squashed: List[float] = []
    smeared_squashed: List[float] = []

    for shape in ("cube", "sphere", "cylinder"):
        for size in ("small", "large"):
            corners = _nominal_corners(shape, size)
            for _ in range(samples_per_class // 2):
                rot = _random_rotation(rng)
                extent = _aabb_extent(corners, rot)
                z_xy = _z_xy_axis_ratio(extent)
                per_shape[shape].append(z_xy)
                e = [abs(float(v)) for v in extent]
                if e[2] <= min(e[0], e[1]):
                    elong = max(e) / (min(e) + 1e-8)
                    if elong < 1.35:
                        healthy_squashed.append(z_xy)
                    smeared = [e[0], e[1], e[2] * 0.35]
                    if smeared[2] <= min(smeared[0], smeared[1]):
                        smeared_squashed.append(_z_xy_axis_ratio(smeared))

    cube_sphere = per_shape["cube"] + per_shape["sphere"]
    cyl = per_shape["cylinder"]

    cs_p90 = float(np.percentile(cube_sphere, 90))
    cyl_p10 = float(np.percentile(cyl, 10))

    cylinder_min = round(max(1.15, (cs_p90 + cyl_p10) / 2), 4)
    sphere_lo = round(float(np.percentile(cube_sphere, 10)), 4)
    sphere_hi = round(float(np.percentile(cube_sphere, 90)), 4)

    if healthy_squashed and smeared_squashed:
        hi = float(np.percentile(healthy_squashed, 10))
        lo = float(np.percentile(smeared_squashed, 90))
        z_collapsed_max = round((hi + lo) / 2, 4)
        z_collapsed_max = max(0.32, min(0.42, z_collapsed_max))
    else:
        z_collapsed_max = 0.38

    thresholds = ShapeGeometryThresholds(
        z_collapsed_max=z_collapsed_max,
        cylinder_min_z_xy=cylinder_min,
        sphere_z_xy_min=sphere_lo,
        sphere_z_xy_max=sphere_hi,
        n_calibration_samples=sum(len(v) for v in per_shape.values()),
        calibration_source="clevr_nominal_monte_carlo",
    )
    return thresholds, per_shape


def calibration_report(
    thresholds: ShapeGeometryThresholds,
    per_shape: Dict[str, List[float]],
) -> str:
    lines = [
        "## Calibrated extent thresholds (CLEVR GT Monte Carlo)",
        "",
        f"- Samples per shape class: **{thresholds.n_calibration_samples // 3}** rotations × 2 sizes",
        f"- `z_collapsed_max`: **{thresholds.z_collapsed_max}** (midpoint healthy vs synthetic depth-smear samples)",
        f"- `cylinder_min_z_xy`: **{thresholds.cylinder_min_z_xy}** (midpoint cube/sphere p90 vs cylinder p10)",
        f"- `sphere_z_xy` band: **[{thresholds.sphere_z_xy_min}, {thresholds.sphere_z_xy_max}]**",
        "",
        "### z_xy distribution (axis formula, per GT shape)",
        "",
        "| shape | p10 | p50 | p90 |",
        "|-------|-----|-----|-----|",
    ]
    for shape in ("cube", "sphere", "cylinder"):
        vals = per_shape.get(shape, [])
        if not vals:
            continue
        arr = np.asarray(vals)
        lines.append(
            f"| {shape} | {np.percentile(arr, 10):.3f} | {np.median(arr):.3f} | {np.percentile(arr, 90):.3f} |"
        )
    lines += [
        "",
        "### Regression anchors (test.png run extents)",
        "",
        "| object | z_xy | z_collapsed | expected branch |",
        "|--------|------|-------------|-----------------|",
    ]
    anchors = {
        "obj_06": ([0.033411, 0.07717, 0.096975], "geometry_override"),
        "obj_02": ([0.114504, 0.114237, 0.042595], "abstained_low_confidence"),
    }
    for oid, (extent, branch) in anchors.items():
        z_xy = _z_xy_axis_ratio(extent)
        collapsed = _is_z_collapsed(extent, thresholds.z_collapsed_max)
        lines.append(f"| {oid} | {z_xy:.3f} | {collapsed} | {branch} |")
    return "\n".join(lines)
