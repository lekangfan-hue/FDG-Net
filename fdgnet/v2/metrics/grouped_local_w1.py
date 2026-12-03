"""Within-Condition Local W1@K evaluated strictly on independent MC-B samples."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from fdgnet.v2.metrics.conditional_geometry import pairwise_l2


def _exact_local_w1_pair(
    p_flat: np.ndarray,
    q_flat: np.ndarray,
    inv_sqrt_td: float,
) -> float:
    """Exact W1 between P_i [M, TD] and equal-weight K-neighbor mixture Q [K*M, TD]."""
    cost = cdist(p_flat, q_flat, metric="euclidean") * inv_sqrt_td
    m_a, m_b = cost.shape
    if m_a == m_b:
        r, c = linear_sum_assignment(cost)
        return float(cost[r, c].mean())
    rep = m_b // m_a
    expanded = np.repeat(cost, rep, axis=0)
    r, c = linear_sum_assignment(expanded)
    return float(expanded[r, c].mean())


def _select_k_neighbors_tie_safe(
    dists: np.ndarray,
    k: int,
    rng: np.random.Generator,
    tol: float = 1e-10,
) -> np.ndarray:
    """Select K smallest indices with deterministic random tie-breaking (no index-order bias)."""
    # Add tiny random rank key ONLY as secondary sort key after rounding to tol buckets
    buckets = np.round(dists / tol).astype(np.int64)
    tie_key = rng.random(len(dists))
    order = np.lexsort((tie_key, buckets))
    return order[:k]


def _worker_group_local_w1(
    args: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, Tuple[int, ...], int]
) -> Tuple[int, Dict[int, Tuple[float, float]]]:
    g_id, flat_g, dz_g, do_g, inv_sqrt_td, k_values, seed = args
    n_g, _, td = flat_g.shape
    rng = np.random.default_rng(seed)
    out: Dict[int, Tuple[float, float]] = {}

    for k in k_values:
        k_eff = min(int(k), n_g - 1)
        m_vals = []
        o_vals = []
        for i in range(n_g):
            cand = np.array([j for j in range(n_g) if j != i], dtype=np.int64)
            m_pick = cand[_select_k_neighbors_tie_safe(dz_g[i, cand], k_eff, rng)]
            o_pick = cand[_select_k_neighbors_tie_safe(do_g[i, cand], k_eff, rng)]

            p_i = flat_g[i]
            loc_m = flat_g[m_pick].reshape(-1, td)
            loc_o = flat_g[o_pick].reshape(-1, td)
            m_vals.append(_exact_local_w1_pair(p_i, loc_m, inv_sqrt_td))
            o_vals.append(_exact_local_w1_pair(p_i, loc_o, inv_sqrt_td))
        out[int(k)] = (float(np.mean(m_vals)), float(np.mean(o_vals)))
    return int(g_id), out


def compute_within_condition_local_w1(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    mc_futures_eval: np.ndarray,
    group_ids: np.ndarray,
    scales: Optional[np.ndarray] = None,
    k_values: Sequence[int] = (3, 5),
    tie_seed: int = 2026,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute Within-Condition Local W1@K using independent MC-B futures strictly inside each Condition Group."""
    d_z = pairwise_l2(embeddings)
    d_o = np.asarray(oracle_w1, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    unique_groups = np.unique(gids)

    arr = np.asarray(mc_futures_eval, dtype=np.float64)
    n, m_mc, T, D = arr.shape
    if scales is not None:
        s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
        arr = arr / s[None, None, None, :]
    flat_scaled = arr.reshape(n, m_mc, T * D)
    inv_sqrt_td = 1.0 / np.sqrt(float(T * D))
    ks = tuple(int(k) for k in k_values)

    tasks = []
    for pos, g in enumerate(unique_groups):
        idx = np.where(gids == g)[0]
        if len(idx) < 2:
            continue
        tasks.append(
            (
                int(g),
                flat_scaled[idx],
                d_z[np.ix_(idx, idx)],
                d_o[np.ix_(idx, idx)],
                inv_sqrt_td,
                ks,
                int(tie_seed) + pos * 97,
            )
        )

    if num_workers is None:
        num_workers = min(max(os.cpu_count() or 1, 1), 8)

    per_group_model: Dict[int, Dict[int, float]] = {k: {} for k in ks}
    per_group_oracle: Dict[int, Dict[int, float]] = {k: {} for k in ks}

    if len(tasks) <= 2 or num_workers <= 1:
        results = [_worker_group_local_w1(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(num_workers, len(tasks))) as ex:
            results = list(ex.map(_worker_group_local_w1, tasks))

    for g_id, k_dict in results:
        for k in ks:
            m_v, o_v = k_dict[k]
            per_group_model[k][g_id] = m_v
            per_group_oracle[k][g_id] = o_v

    summary: Dict[str, Any] = {}
    for k in ks:
        m_list = list(per_group_model[k].values())
        o_list = list(per_group_oracle[k].values())
        m_mean = float(np.mean(m_list)) if m_list else float("nan")
        o_mean = float(np.mean(o_list)) if o_list else float("nan")
        summary[f"within_c_local_w1@{k}"] = m_mean
        summary[f"oracle_within_c_local_w1@{k}"] = o_mean
        summary[f"within_c_local_w1@{k}_gap"] = m_mean - o_mean
        summary[f"within_c_local_w1@{k}_per_group"] = per_group_model[k]
        summary[f"oracle_within_c_local_w1@{k}_per_group"] = per_group_oracle[k]

    return summary
