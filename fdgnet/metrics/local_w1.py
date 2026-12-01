"""Local W1@K evaluation comparing model-retrieved vs Oracle-retrieved local distributions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from fdgnet.metrics.spearman import pairwise_embedding_distances
from fdgnet.oracle.empirical_w1 import sinkhorn_w1_from_cost


def _w1_from_flat_scaled(
    p_flat: np.ndarray,
    q_flat: np.ndarray,
    inv_sqrt_td: float,
    w1_method: str,
    sinkhorn_reg: float,
) -> float:
    cost = cdist(p_flat, q_flat, metric="euclidean") * inv_sqrt_td
    m_a, m_b = cost.shape
    if w1_method == "sinkhorn":
        return sinkhorn_w1_from_cost(cost, reg=sinkhorn_reg)
    if m_a == m_b:
        r, c = linear_sum_assignment(cost)
        return float(cost[r, c].mean())
    if m_b % m_a == 0 and m_b <= 1280:
        expanded = np.repeat(cost, m_b // m_a, axis=0)
        r, c = linear_sum_assignment(expanded)
        return float(expanded[r, c].mean())
    if m_a % m_b == 0 and m_a <= 1280:
        expanded = np.repeat(cost, m_a // m_b, axis=1)
        r, c = linear_sum_assignment(expanded)
        return float(expanded[r, c].mean())
    return sinkhorn_w1_from_cost(cost, reg=sinkhorn_reg)


def _worker_local_w1_chunk(
    args: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, str, float]
) -> Tuple[np.ndarray, np.ndarray]:
    flat_scaled, q_indices, nbrs_model, nbrs_oracle, inv_sqrt_td, w1_method, sinkhorn_reg = args
    n_q = len(q_indices)
    out_m = np.zeros(n_q, dtype=np.float64)
    out_o = np.zeros(n_q, dtype=np.float64)
    td = flat_scaled.shape[2]
    for pos, i in enumerate(q_indices):
        p_i = flat_scaled[i]  # [M, TD]
        loc_m = flat_scaled[nbrs_model[i]].reshape(-1, td)
        loc_o = flat_scaled[nbrs_oracle[i]].reshape(-1, td)
        out_m[pos] = _w1_from_flat_scaled(p_i, loc_m, inv_sqrt_td, w1_method, sinkhorn_reg)
        out_o[pos] = _w1_from_flat_scaled(p_i, loc_o, inv_sqrt_td, w1_method, sinkhorn_reg)
    return out_m, out_o


def compute_local_w1_at_k(
    embeddings: np.ndarray,
    oracle_w1_matrix: np.ndarray,
    mc_futures: np.ndarray,
    scales: Optional[np.ndarray] = None,
    k: int = 10,
    w1_method: str = "exact_lsa",
    sinkhorn_reg: float = 0.05,
    max_queries: Optional[int] = None,
    num_workers: Optional[int] = None,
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

    arr = np.asarray(mc_futures, dtype=np.float64)
    _, m_mc, T, D = arr.shape
    if scales is not None:
        s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
        arr = arr / s[None, None, None, :]
    flat_scaled = arr.reshape(n, m_mc, T * D)
    inv_sqrt_td = 1.0 / np.sqrt(float(T * D))

    if num_workers is None:
        num_workers = min(max(os.cpu_count() or 1, 1), 8)

    if len(query_indices) < 24 or num_workers <= 1:
        model_w1, oracle_w1 = _worker_local_w1_chunk(
            (flat_scaled, query_indices, nbrs_model, nbrs_oracle, inv_sqrt_td, w1_method, sinkhorn_reg)
        )
    else:
        chunks = np.array_split(query_indices, min(num_workers, len(query_indices)))
        tasks = [
            (flat_scaled, ch, nbrs_model, nbrs_oracle, inv_sqrt_td, w1_method, sinkhorn_reg)
            for ch in chunks
            if len(ch) > 0
        ]
        m_parts, o_parts = [], []
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            for out_m, out_o in ex.map(_worker_local_w1_chunk, tasks):
                m_parts.append(out_m)
                o_parts.append(out_o)
        model_w1 = np.concatenate(m_parts, axis=0)
        oracle_w1 = np.concatenate(o_parts, axis=0)

    return {
        f"local_w1@{k}": float(model_w1.mean()),
        f"local_w1@{k}_std": float(model_w1.std()),
        f"oracle_local_w1@{k}": float(oracle_w1.mean()),
        f"local_w1@{k}_gap": float(model_w1.mean() - oracle_w1.mean()),
        f"local_w1@{k}_per_anchor": model_w1,
        f"oracle_local_w1@{k}_per_anchor": oracle_w1,
    }
