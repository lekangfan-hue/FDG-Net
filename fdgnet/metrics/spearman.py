"""Spearman rank correlation between embedding distances and Oracle W1 distances."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def pairwise_embedding_distances(embeddings: np.ndarray) -> np.ndarray:
    """Compute symmetric [N, N] Euclidean distance matrix in embedding space."""
    emb = np.asarray(embeddings, dtype=np.float64)
    dist = cdist(emb, emb, metric="euclidean")
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float64)


def compute_spearman_geometry(
    embeddings: np.ndarray,
    oracle_w1_matrix: np.ndarray,
) -> Dict[str, float]:
    """Compute global and per-anchor mean Spearman correlation between d_Z and d_Oracle."""
    d_z = pairwise_embedding_distances(embeddings)
    d_o = np.asarray(oracle_w1_matrix, dtype=np.float64)
    n = d_o.shape[0]
    triu = np.triu_indices(n, k=1)

    z_pairs = d_z[triu]
    o_pairs = d_o[triu]

    if np.std(z_pairs) < 1e-12 or np.std(o_pairs) < 1e-12:
        global_rho, global_p = 0.0, 1.0
    else:
        res = spearmanr(z_pairs, o_pairs)
        global_rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
        global_p = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    # Per-anchor ranking Spearman (how accurately each query ranks all other anchors)
    anchor_rhos = []
    for i in range(n):
        mask = np.arange(n) != i
        zi = d_z[i, mask]
        oi = d_o[i, mask]
        if np.std(zi) < 1e-12 or np.std(oi) < 1e-12:
            anchor_rhos.append(0.0)
        else:
            r = spearmanr(zi, oi).statistic
            anchor_rhos.append(float(r) if np.isfinite(r) else 0.0)

    return {
        "spearman": global_rho,
        "spearman_pvalue": global_p,
        "anchor_spearman_mean": float(np.mean(anchor_rhos)),
        "anchor_spearman_std": float(np.std(anchor_rhos)),
    }


def paired_bootstrap_ci(
    values: np.ndarray,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via bootstrap resampling."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    if arr.size == 1:
        v = float(arr[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = 1.0 - confidence_level
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return float(arr.mean()), low, high
