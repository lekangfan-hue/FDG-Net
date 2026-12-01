"""Standardized trajectory path metric c(Y, Y') for Oracle W1 computation."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.distance import cdist


def compute_variable_scales(train_futures: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute per-variable standardization scales s_d strictly from training trajectories."""
    arr = np.asarray(train_futures, dtype=np.float64)
    if arr.ndim == 3:
        # [N, T, D]
        scales = arr.std(axis=(0, 1))
    elif arr.ndim == 4:
        # [N, M, T, D]
        scales = arr.std(axis=(0, 1, 2))
    else:
        raise ValueError(f"Expected 3D or 4D futures array, got shape {arr.shape}")
    return np.maximum(scales, eps).astype(np.float64)


def pairwise_trajectory_cost(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    scales: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute [M_a, M_b] ground cost matrix c(Y, Y') between trajectory ensembles.

    c(Y, Y') = sqrt( (1 / (T * D)) * sum_{t,d} ((Y_{t,d} - Y'_{t,d}) / s_d)^2 ).
    """
    a = np.asarray(samples_a, dtype=np.float64)
    b = np.asarray(samples_b, dtype=np.float64)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError(f"Expected [M, T, D] arrays, got {a.shape} and {b.shape}")
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Trajectory shapes mismatch: {a.shape[1:]} vs {b.shape[1:]}")

    _, T, D = a.shape
    if scales is not None:
        s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
        a_norm = a / s[None, None, :]
        b_norm = b / s[None, None, :]
    else:
        a_norm = a
        b_norm = b

    a_flat = a_norm.reshape(a.shape[0], T * D)
    b_flat = b_norm.reshape(b.shape[0], T * D)
    cost = cdist(a_flat, b_flat, metric="euclidean") / np.sqrt(float(T * D))
    return cost
