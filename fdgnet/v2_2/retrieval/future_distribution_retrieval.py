"""Phase 4: Embedding-space Top-K retrieval & empirical conditional distribution construction (uniform & distance-weighted)."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial.distance import cdist


def enforce_temporal_split_gap(
    train_end_idx: int,
    test_start_idx: int,
    history_length: int,
    prediction_length: int,
) -> None:
    """Assert strict non-overlapping temporal gap >= H + T between train library and test queries."""
    min_gap = int(history_length) + int(prediction_length)
    actual_gap = int(test_start_idx) - int(train_end_idx)
    if actual_gap < min_gap:
        raise ValueError(
            f"Temporal leakage risk: test_start ({test_start_idx}) - train_end ({train_end_idx}) "
            f"= {actual_gap} < required gap H+T = {min_gap}."
        )


def retrieve_topk_neighbors(
    query_embeddings: np.ndarray,
    library_embeddings: np.ndarray,
    k: int,
    weighting: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve Top-K training library neighbors and normalized weights for each query.

    Args:
        query_embeddings: [N_q, D_z]
        library_embeddings: [N_lib, D_z] (strictly from training set!)
        k: number of nearest neighbors
        weighting: 'uniform' or 'distance' (adaptive Gaussian kernel weights)
    Returns:
        indices: [N_q, K] library neighbor indices
        weights: [N_q, K] strictly positive weights summing to 1 per query
    """
    q = np.asarray(query_embeddings, dtype=np.float64)
    lib = np.asarray(library_embeddings, dtype=np.float64)
    k_eff = min(int(k), lib.shape[0])
    dists = cdist(q, lib, metric="euclidean")  # [N_q, N_lib]

    # Partition then sort Top-K indices per query
    part = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(q.shape[0])[:, None]
    part_dists = dists[row_idx, part]
    order = np.argsort(part_dists, axis=1)
    indices = part[row_idx, order]
    sorted_dists = part_dists[row_idx, order]

    if weighting == "uniform":
        weights = np.full((q.shape[0], k_eff), 1.0 / float(k_eff), dtype=np.float64)
    elif weighting == "distance":
        # Adaptive local bandwidth per query = median neighbor distance + eps
        scale = np.maximum(np.median(sorted_dists, axis=1, keepdims=True), 1e-6)
        logits = -sorted_dists / scale
        logits -= np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        weights = w / np.sum(w, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown retrieval weighting '{weighting}'; expected 'uniform' or 'distance'")
    return indices.astype(np.int64), weights.astype(np.float64)


def retrieve_topk_from_distance_matrix(
    dist_matrix: np.ndarray,
    k: int,
    weighting: str = "uniform",
) -> Tuple[np.ndarray, np.ndarray]:
    """Retrieve Top-K neighbors from a precomputed [N_q, N_lib] distance matrix (e.g., Oracle Neighbor upper bound)."""
    dists = np.asarray(dist_matrix, dtype=np.float64)
    k_eff = min(int(k), dists.shape[1])
    part = np.argpartition(dists, kth=k_eff - 1, axis=1)[:, :k_eff]
    row_idx = np.arange(dists.shape[0])[:, None]
    part_dists = dists[row_idx, part]
    order = np.argsort(part_dists, axis=1)
    indices = part[row_idx, order]
    sorted_dists = part_dists[row_idx, order]

    if weighting == "uniform":
        weights = np.full((dists.shape[0], k_eff), 1.0 / float(k_eff), dtype=np.float64)
    elif weighting == "distance":
        scale = np.maximum(np.median(sorted_dists, axis=1, keepdims=True), 1e-6)
        logits = -sorted_dists / scale
        logits -= np.max(logits, axis=1, keepdims=True)
        w = np.exp(logits)
        weights = w / np.sum(w, axis=1, keepdims=True)
    else:
        raise ValueError(f"Unknown weighting '{weighting}'")
    return indices.astype(np.int64), weights.astype(np.float64)


def build_retrieved_distribution(
    neighbor_indices: np.ndarray,
    neighbor_weights: np.ndarray,
    library_futures: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gather retrieved future trajectories [N_q, K, T, D] and their weights [N_q, K]."""
    retrieved = library_futures[neighbor_indices]  # [N_q, K, T, D]
    return retrieved, neighbor_weights
