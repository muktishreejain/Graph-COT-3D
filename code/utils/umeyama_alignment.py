"""
Umeyama similarity transform for aligning predicted 3D centroids to CLEVR GT.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def umeyama_alignment(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    estimate_scale: bool = True,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Estimate similarity transform: dst ≈ scale * R @ src + t

    Args:
        src: (N, 3) predicted points
        dst: (N, 3) ground-truth points

    Returns:
        (scale, R (3x3), t (3,))
    """
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    cov = dst_c.T @ src_c / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt

    if estimate_scale:
        var_src = (src_c ** 2).sum() / n
        scale = float(np.trace(np.diag(D) @ S) / max(var_src, 1e-10))
    else:
        scale = 1.0

    t = mu_dst - scale * R @ mu_src
    return scale, R, t


def apply_alignment(points: np.ndarray, scale: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (scale * (R @ points.T).T) + t


def alignment_errors(
    pred_centroids: np.ndarray,
    gt_centroids: np.ndarray,
) -> dict:
    """Compute centroid / depth / position errors after Umeyama alignment."""
    if len(pred_centroids) < 3:
        diff = pred_centroids - gt_centroids
    else:
        scale, R, t = umeyama_alignment(pred_centroids, gt_centroids)
        aligned = apply_alignment(pred_centroids, scale, R, t)
        diff = aligned - gt_centroids

    dists = np.linalg.norm(diff, axis=1)
    depth_err = np.abs(diff[:, 2])
    return {
        "centroid_error_mean": round(float(dists.mean()), 6),
        "centroid_error_median": round(float(np.median(dists)), 6),
        "depth_error_mean": round(float(depth_err.mean()), 6),
        "position_error_rmse": round(float(np.sqrt((diff ** 2).mean())), 6),
        "num_matched": int(len(dists)),
    }
