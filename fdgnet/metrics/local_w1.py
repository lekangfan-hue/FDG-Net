"""Local W1@K evaluation comparing model-retrieved vs Oracle-retrieved local distributions."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from fdgnet.metrics.spearman import pairwise_embedding_distances
from fdgnet.oracle.empirical_w1 import compute_oracle_w1


def compute_local_w1_at_k(
    embeddings: np.ndarray,
    oracle_w1_matrix: np.ndarray,
    mc_futures: np.ndarray,
    scales: Optional[np.ndarray] = None,
    k: int = 10,
    w1_method: str = "exact_lsa",
    sinkhorn_reg: float = 0.05,
    max_queries: Optional[int] = None,
) -> Dict[str, object]:
    """Compute W1(P_i, hat P_i^{local}) where hat P_i^{local} = (1/K) sum_{j in N_K(i)} hat P_j.

    Strictly excludes self (j != i) for both model and Oracle neighborhoods.
    """
    d_z = pairwise_embedding_distances(embeddings)
    d_o = np.asarray(oracle_w1_matrix, dtype=np.float64)
    n = d_o.shape[0]
    k_eff = min(int(k), n - 1)

    d_z_ns = d_z.copy()
    d_o_ns = d_o.copy()
    np.fill_diagonal(d_z_ns, np.inf)
    np.fill_diagonal(d_o_ns, np.inf)

    nbrs_model = np.argsort(d_z_ns, axis=1)[:, :k_eff]
    nbrs_oracle = np.argsort(d_o_ns, axis=1)[:, :k_eff]

    if max_queries is not None and max_queries < n:
        query_indices = np.linspace(0, n - 1, max_queries, dtype=int)
    else:
        query_indices = np.arange(n, dtype=int)

    model_w1 = np.zeros(len(query_indices), dtype=np.float64)
    oracle_w1 = np.zeros(len(query_indices), dtype=np.float64)

    for idx_pos, i in enumerate(query_indices):
        p_i = mc_futures[i]  # [M, T, D]
        # Concatenate K neighbors' MC samples -> equal-weight empirical mixture [K*M, T, D]
        local_model = mc_futures[nbrs_model[i]].reshape(-1, p_i.shape[1], p_i.shape[2])
        local_oracle = mc_futures[nbrs_oracle[i]].reshape(-1, p_i.shape[1], p_i.shape[2])

        model_w1[idx_pos] = compute_oracle_w1(
            p_i,
            local_model,
            scales=scales,
            method=w1_method,
            sinkhorn_reg=sinkhorn_reg,
        )
        oracle_w1[idx_pos] = compute_oracle_w1(
            p_i,
            local_oracle,
            scales=scales,
            method=w1_method,
            sinkhorn_reg=sinkhorn_reg,
        )

    return {
        f"local_w1@{k}": float(model_w1.mean()),
        f"local_w1@{k}_std": float(model_w1.std()),
        f"oracle_local_w1@{k}": float(oracle_w1.mean()),
        f"local_w1@{k}_gap": float(model_w1.mean() - oracle_w1.mean()),
        f"local_w1@{k}_per_anchor": model_w1,
        f"oracle_local_w1@{k}_per_anchor": oracle_w1,
    }
