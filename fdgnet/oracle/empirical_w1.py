"""Empirical Wasserstein-1 (W1) computation via exact linear assignment and Sinkhorn."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from fdgnet.oracle.path_metric import pairwise_trajectory_cost


def sinkhorn_w1_from_cost(
    cost_matrix: np.ndarray,
    reg: float = 0.05,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> float:
    """Compute entropic-regularized transport cost (Sinkhorn) in log-domain."""
    C = np.asarray(cost_matrix, dtype=np.float64)
    m, n = C.shape
    # Adaptive regularization relative to median cost scale to prevent underflow
    scale = max(float(np.median(C)), 1e-4)
    eps = max(reg * scale, 1e-5)

    log_a = np.full(m, -np.log(m), dtype=np.float64)
    log_b = np.full(n, -np.log(n), dtype=np.float64)
    log_K = -C / eps

    u = np.zeros(m, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)

    for _ in range(max_iter):
        u_prev = u
        # log-sum-exp over columns
        tmp_u = log_K + v[None, :]
        m_u = np.max(tmp_u, axis=1)
        u = log_a - (m_u + np.log(np.sum(np.exp(tmp_u - m_u[:, None]), axis=1) + 1e-300))

        tmp_v = log_K.T + u[None, :]
        m_v = np.max(tmp_v, axis=1)
        v = log_b - (m_v + np.log(np.sum(np.exp(tmp_v - m_v[:, None]), axis=1) + 1e-300))

        if np.max(np.abs(u - u_prev)) < tol:
            break

    log_P = u[:, None] + log_K + v[None, :]
    P = np.exp(log_P)
    return float(max(0.0, np.sum(P * C)))


def compute_oracle_w1(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    scales: Optional[np.ndarray] = None,
    method: str = "exact_lsa",
    sinkhorn_reg: float = 0.05,
    sinkhorn_max_iter: int = 100,
) -> float:
    """Compute empirical W1 between two empirical trajectory distributions [M_a, T, D] & [M_b, T, D]."""
    cost = pairwise_trajectory_cost(samples_a, samples_b, scales=scales)
    m_a, m_b = cost.shape

    if method == "sinkhorn":
        return sinkhorn_w1_from_cost(cost, reg=sinkhorn_reg, max_iter=sinkhorn_max_iter)

    if m_a == m_b:
        row_ind, col_ind = linear_sum_assignment(cost)
        return float(cost[row_ind, col_ind].mean())

    # Exact uniform-weight matching when one sample size is an integer multiple of the other
    if m_b % m_a == 0 and m_b <= 1280:
        rep = m_b // m_a
        expanded = np.repeat(cost, rep, axis=0)
        row_ind, col_ind = linear_sum_assignment(expanded)
        return float(expanded[row_ind, col_ind].mean())
    if m_a % m_b == 0 and m_a <= 1280:
        rep = m_a // m_b
        expanded = np.repeat(cost, rep, axis=1)
        row_ind, col_ind = linear_sum_assignment(expanded)
        return float(expanded[row_ind, col_ind].mean())

    return sinkhorn_w1_from_cost(cost, reg=sinkhorn_reg, max_iter=sinkhorn_max_iter)


def _worker_row_block(
    args: Tuple[np.ndarray, int, int, str, float, int]
) -> Tuple[int, int, np.ndarray]:
    flat_scaled, start_i, end_i, method, sinkhorn_reg, sinkhorn_max_iter = args
    n, m, td = flat_scaled.shape
    inv_sqrt_td = 1.0 / np.sqrt(float(td))
    rows_out = np.zeros((end_i - start_i, n), dtype=np.float32)

    for local_idx, i in enumerate(range(start_i, end_i)):
        ai = flat_scaled[i]
        for j in range(i + 1, n):
            cost = cdist(ai, flat_scaled[j], metric="euclidean") * inv_sqrt_td
            if method == "sinkhorn":
                val = sinkhorn_w1_from_cost(cost, reg=sinkhorn_reg, max_iter=sinkhorn_max_iter)
            else:
                r, c = linear_sum_assignment(cost)
                val = float(cost[r, c].mean())
            rows_out[local_idx, j] = val
    return start_i, end_i, rows_out


def compute_pairwise_w1_matrix(
    mc_samples: np.ndarray,
    scales: Optional[np.ndarray] = None,
    method: str = "exact_lsa",
    sinkhorn_reg: float = 0.05,
    sinkhorn_max_iter: int = 100,
    num_workers: Optional[int] = None,
) -> np.ndarray:
    """Compute symmetric [N, N] pairwise empirical W1 distance matrix with zero diagonal."""
    arr = np.asarray(mc_samples, dtype=np.float64)
    n, m, T, D = arr.shape
    if scales is not None:
        s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
        arr = arr / s[None, None, None, :]
    flat_scaled = arr.reshape(n, m, T * D)

    if num_workers is None:
        num_workers = min(max(os.cpu_count() or 1, 1), 8)

    # Small matrices are faster without process spawning overhead
    if n <= 64 or num_workers <= 1:
        _, _, upper = _worker_row_block(
            (flat_scaled, 0, n, method, sinkhorn_reg, sinkhorn_max_iter)
        )
        dist = upper + upper.T
        np.fill_diagonal(dist, 0.0)
        return dist.astype(np.float32)

    # Balance work across chunks (earlier rows have more columns j > i)
    num_chunks = min(num_workers * 4, n)
    chunk_edges = np.linspace(0, n, num_chunks + 1, dtype=int)
    tasks = []
    for k in range(num_chunks):
        s_i, e_i = int(chunk_edges[k]), int(chunk_edges[k + 1])
        if s_i < e_i:
            tasks.append((flat_scaled, s_i, e_i, method, sinkhorn_reg, sinkhorn_max_iter))

    dist = np.zeros((n, n), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        for s_i, e_i, block in ex.map(_worker_row_block, tasks):
            dist[s_i:e_i, :] = block
    dist = dist + dist.T
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)
