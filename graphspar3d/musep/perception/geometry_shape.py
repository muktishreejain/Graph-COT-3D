"""
Classify CLEVR shape from per-object VGGT point clouds.

Uses surface-normal structure, PCA isotropy, and extent ratios — no new models.
Returns P{cube, sphere, cylinder}.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

CLEVR_SHAPES = ("cube", "sphere", "cylinder")


def _pca_eigenvalues(points: np.ndarray) -> np.ndarray:
    centered = points - points.mean(axis=0)
    if len(centered) < 4:
        return np.array([1.0, 1.0, 1.0])
    cov = np.cov(centered.T)
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    return np.maximum(evals, 1e-10)


def _estimate_normals(points: np.ndarray, k: int = 12, max_samples: int = 400, seed: int = 42) -> np.ndarray:
    n = len(points)
    if n < k + 2:
        return np.zeros((0, 3))

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(n, min(n, max_samples), replace=False)
    pts = points[sample_idx]
    centroid = points.mean(axis=0)
    normals: list[np.ndarray] = []

    for p in pts:
        dists = np.linalg.norm(points - p, axis=1)
        nn = np.argpartition(dists, min(k + 1, len(dists) - 1))[: k + 1]
        patch = points[nn] - points[nn].mean(axis=0)
        if len(patch) < 3:
            continue
        _, _, vh = np.linalg.svd(patch, full_matrices=False)
        normal = vh[-1]
        if np.dot(normal, p - centroid) < 0:
            normal = -normal
        norm = np.linalg.norm(normal)
        if norm > 1e-8:
            normals.append(normal / norm)

    if not normals:
        return np.zeros((0, 3))
    return np.asarray(normals)


def _radial_alignment(points: np.ndarray, normals: np.ndarray) -> float:
    if len(normals) < 5:
        return 0.5
    c = points.mean(axis=0)
    n = min(len(points), len(normals), 200)
    idx = np.linspace(0, min(len(points), len(normals)) - 1, n, dtype=int)
    radial_dirs = points[idx] - c
    radial_dirs /= np.linalg.norm(radial_dirs, axis=1, keepdims=True) + 1e-8
    return float(np.abs((normals[:n] * radial_dirs).sum(axis=1)).mean())


def _sphere_scores(points: np.ndarray, evals: np.ndarray) -> float:
    p = evals / evals.sum()
    uniformity = float(np.clip(1.0 - np.std(p) * np.sqrt(3.0), 0.0, 1.0))

    c = points.mean(axis=0)
    radii = np.linalg.norm(points - c, axis=1)
    cv = float(radii.std() / (radii.mean() + 1e-8))
    radial = float(np.clip(1.0 - cv / 0.4, 0.0, 1.0))

    normals = _estimate_normals(points)
    if len(normals) > 0:
        idx = np.random.default_rng(42).choice(len(points), min(len(points), len(normals)), replace=False)
        radial_dirs = points[idx] - c
        radial_dirs /= np.linalg.norm(radial_dirs, axis=1, keepdims=True) + 1e-8
        align = float(np.abs((normals * radial_dirs).sum(axis=1)).mean())
    else:
        align = 0.5

    return uniformity * 0.45 + radial * 0.35 + align * 0.2


def _cube_scores(points: np.ndarray, normals: np.ndarray) -> float:
    if len(normals) < 8:
        return 0.2

    abs_n = np.abs(normals)
    abs_n /= np.linalg.norm(abs_n, axis=1, keepdims=True) + 1e-8
    axis_votes = np.argmax(abs_n, axis=1)
    counts = np.bincount(axis_votes, minlength=3).astype(float)
    balance = float(np.clip(1.0 - counts.std() / (counts.mean() + 1e-8), 0.0, 1.0))

    # Cube faces produce normals concentrated near six axis directions.
    snapped = np.round(abs_n * 4) / 4.0
    snap_energy = float(np.mean(np.max(snapped, axis=1)))

    evals = _pca_eigenvalues(points)
    elongation = float(evals[0] / (evals[1] + 1e-8))
    compact = float(np.clip(1.2 - abs(elongation - 1.0), 0.0, 1.0))

    return balance * 0.45 + snap_energy * 0.35 + compact * 0.2


def _cylinder_scores(points: np.ndarray, evals: np.ndarray, extent: Sequence[float]) -> float:
    dims = sorted(abs(float(v)) for v in extent[:3])
    a, b, c = [max(d, 1e-8) for d in dims]
    elongation = c / b
    elong_score = float(np.clip((elongation - 1.05) / 0.8, 0.0, 1.0))

    p = evals / evals.sum()
    anisotropy = float(np.clip(np.std(p) * np.sqrt(3.0), 0.0, 1.0))

    centered = points - points.mean(axis=0)
    axis = evals.argmax()
    axis_vec = np.linalg.eigh(np.cov(centered.T))[1][:, axis]
    proj = centered @ axis_vec
    radial = centered - np.outer(proj, axis_vec)
    radial_dist = np.linalg.norm(radial, axis=1)
    radial_cv = float(radial_dist.std() / (radial_dist.mean() + 1e-8))
    radial_sym = float(np.clip(1.0 - radial_cv / 0.5, 0.0, 1.0))

    return elong_score * 0.45 + anisotropy * 0.25 + radial_sym * 0.3


def _extent_priors(extent: Sequence[float]) -> Dict[str, float]:
    """Soft CLEVR priors from axis-aligned VGGT extent."""
    dims = sorted(abs(float(v)) for v in extent[:3])
    a, b, c = [max(d, 1e-8) for d in dims]
    elong = c / b
    flat_xy = b / a

    sphere_p = float(np.clip(1.25 - elong, 0.0, 1.0)) * float(np.clip(1.15 - abs(flat_xy - 1.0), 0.0, 1.0))
    cube_p = float(np.clip(1.2 - abs(elong - 1.0) / 0.25, 0.0, 1.0)) * float(
        np.clip(1.15 - abs(flat_xy - 1.0) / 0.2, 0.0, 1.0)
    )
    cyl_p = float(np.clip((elong - 1.08) / 0.35, 0.0, 1.0)) * float(np.clip(flat_xy / 1.4, 0.2, 1.0))
    return {"sphere": sphere_p, "cube": cube_p, "cylinder": cyl_p}


def classify_shape_from_pointcloud(
    points: np.ndarray,
    extent: Sequence[float],
) -> Tuple[str, float, Dict[str, float]]:
    """
    Classify shape from VGGT points + axis extent.

    Returns (best_shape, confidence, {cube, sphere, cylinder} probabilities).
    """
    if points is None or len(points) < 20:
        return _fallback_from_extent(extent)

    evals = _pca_eigenvalues(points)
    normals = _estimate_normals(points)
    priors = _extent_priors(extent)
    align = _radial_alignment(points, normals)

    elong_pca = float(evals[0] / (evals[1] + 1e-8))
    cube_pc = _cube_scores(points, normals) * float(np.clip(1.35 - elong_pca, 0.15, 1.0))

    raw = {
        "cube": cube_pc * (0.35 + 0.65 * priors["cube"]) * (0.45 + 0.55 * (1.0 - align)),
        "sphere": _sphere_scores(points, evals) * (0.35 + 0.65 * priors["sphere"]) * (0.35 + 0.65 * align),
        "cylinder": _cylinder_scores(points, evals, extent) * (0.35 + 0.65 * priors["cylinder"]),
    }
    total = sum(raw.values()) + 1e-8
    probs = {k: float(v / total) for k, v in raw.items()}
    best = max(probs, key=probs.get)
    return best, round(probs[best], 4), {k: round(v, 4) for k, v in probs.items()}


def _fallback_from_extent(extent: Sequence[float]) -> Tuple[str, float, Dict[str, float]]:
    """Low-confidence fallback when too few points."""
    priors = _extent_priors(extent or [1, 1, 1])
    total = sum(priors.values()) + 1e-8
    probs = {k: round(v / total, 4) for k, v in priors.items()}
    best = max(probs, key=probs.get)
    return best, probs[best], probs
