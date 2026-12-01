"""Precision@K neighborhood overlap between embedding space and Oracle W1 space."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from fdgnet.metrics.spearman import pairwise_embedding_distances


def compute_precision_at_k(
    embeddings: np.ndarray,
    oracle_w1_matrix: np.ndarray,
    k_values: Sequence[int] = (5, 10, 20),
) -> Dict[str, object]:
    """Compute Precision@K excluding self-matches for each requested K."""
    d_z = pairwise_embedding_distances(embeddings)
    d_o = np.asarray(oracle_w1_matrix, dtype=np.float64)
    n = d_o.shape[0]

    # Exclude self-matching explicitly
    d_z_ns = d_z.copy()
    d_o_ns = d_o.copy()
    np.fill_diagonal(d_z_ns, np.inf)
    np.fill_diagonal(d_o_ns, np.inf)

    order_z = np.argsort(d_z_ns, axis=1)
    order_o = np.argsort(d_o_ns, axis=1)

    results: Dict[str, object] = {}
    for k in k_values:
        k_eff = min(int(k), n - 1)
        if k_eff <= 0:
            results[f"precision@{k}"] = 0.0
            results[f"precision@{k}_per_anchor"] = np.zeros(n, dtype=np.float64)
            continue
        scores = np.zeros(n, dtype=np.float64)
        for i in range(n):
            top_z = set(order_z[i, :k_eff].tolist())
            top_o = set(order_o[i, :k_eff].tolist())
            scores[i] = len(top_z.intersection(top_o)) / float(k_eff)
        results[f"precision@{k}"] = float(scores.mean())
        results[f"precision@{k}_per_anchor"] = scores
    return results
