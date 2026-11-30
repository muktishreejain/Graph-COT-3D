"""Extent-based geometry helpers for shape arbitration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

if TYPE_CHECKING:
    from graphspar3d.musep.perception.shape_thresholds import ShapeGeometryThresholds


def extent_dims(extent: Sequence[float]) -> tuple[float, float, float]:
    dims = sorted(abs(float(v)) for v in (extent or [0, 0, 0])[:3])
    return dims[0], dims[1], dims[2]


def z_xy_axis_ratio(extent: Sequence[float]) -> float:
    """Depth-axis z relative to mean in-plane extent (VGGT bbox axis order)."""
    e = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(e) < 3:
        return 1.0
    return round(e[2] / ((e[0] + e[1]) / 2.0 + 1e-6), 4)


def z_xy_ratio(extent: Sequence[float]) -> float:
    """Legacy sorted max/min ratio (audit tables)."""
    a, b, c = extent_dims(extent)
    return round(c / max(a, 1e-8), 4)


def sphericity_from_extent(extent: Sequence[float]) -> float:
    a, b, c = extent_dims(extent)
    if c <= 0:
        return 0.0
    return round(min(a, b) / c, 4)


def is_z_collapsed(
    extent: Sequence[float],
    depth_std: float = 0.0,
    geometry_reliability: float = 1.0,
    *,
    z_collapsed_max: float | None = None,
    thresholds: "ShapeGeometryThresholds | None" = None,
) -> bool:
    """
    True when the depth axis (extent[2]) is squashed — monocular depth smearing.

    Elongated cylinders (extent[2] dominant) are never treated as collapsed.
    """
    if thresholds is None:
        from graphspar3d.musep.perception.shape_thresholds import load_shape_thresholds
        thresholds = load_shape_thresholds()
    limit = z_collapsed_max if z_collapsed_max is not None else thresholds.z_collapsed_max
    e = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(e) < 3:
        return True
    if e[2] > min(e[0], e[1]):
        return False
    z_xy = e[2] / ((e[0] + e[1]) / 2.0 + 1e-6)
    if z_xy < limit:
        return True
    return bool(depth_std > 0.12 and geometry_reliability < 0.35)


def extent_profile_hint(
    extent: Sequence[float],
    *,
    xy_tol: float = 0.20,
    cylinder_z_ratio_max: float = 0.88,
    cylinder_z_ratio_min: float = 0.42,
) -> Optional[str]:
    """
    Axis-ordered extent silhouette hint (works when AABB z_xy band mislabels cylinders).

    cylinder: in-plane xy similar, depth axis noticeably thinner than mean xy (top/slant view).
    sphere:   all three axes similar in VGGT order.
    """
    e = [abs(float(v)) for v in (extent or [0, 0, 0])[:3]]
    if len(e) < 3:
        return None
    xy_mean = (e[0] + e[1]) / 2.0
    if xy_mean < 1e-6:
        return None
    if abs(e[0] - e[1]) / xy_mean > xy_tol:
        return None
    z_ratio = e[2] / xy_mean
    if cylinder_z_ratio_min <= z_ratio <= cylinder_z_ratio_max:
        return "cylinder"
    if 0.88 <= z_ratio <= 1.12:
        return "sphere"
    return None


def shape_from_extent(
    extent: Sequence[float],
    thresholds: "ShapeGeometryThresholds | None" = None,
) -> Optional[str]:
    """Map extent ratios to CLEVR shape when geometry is reliable and not collapsed."""
    if thresholds is None:
        from graphspar3d.musep.perception.shape_thresholds import load_shape_thresholds
        thresholds = load_shape_thresholds()
    if is_z_collapsed(extent, thresholds=thresholds):
        return None
    z_xy = z_xy_axis_ratio(extent)
    if z_xy >= thresholds.cylinder_min_z_xy:
        return "cylinder"
    if thresholds.sphere_z_xy_min <= z_xy <= thresholds.sphere_z_xy_max:
        return "sphere"
    return "cube"


def geometry_shape_from_extent(
    extent: Sequence[float],
    thresholds: "ShapeGeometryThresholds | None" = None,
) -> tuple[str, float]:
    """Extent-only shape hint + confidence for audit traces."""
    if thresholds is None:
        from graphspar3d.musep.perception.shape_thresholds import load_shape_thresholds
        thresholds = load_shape_thresholds()
    shape = shape_from_extent(extent, thresholds)
    if shape is None:
        return "cube", 0.25
    z_xy = z_xy_axis_ratio(extent)
    if shape == "cylinder":
        conf = min(1.0, (z_xy - thresholds.cylinder_min_z_xy + 0.2) / 0.6)
    elif shape == "sphere":
        mid = (thresholds.sphere_z_xy_min + thresholds.sphere_z_xy_max) / 2
        conf = min(1.0, 1.0 - abs(z_xy - mid) / 0.35)
    else:
        conf = min(1.0, 0.5 + 0.3 * (1.0 - abs(z_xy - 1.0)))
    return shape, round(max(0.25, conf), 4)
