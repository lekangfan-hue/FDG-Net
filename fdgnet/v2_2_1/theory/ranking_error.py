"""Phase D Theory Helpers: Empirical verification of 3-term error decomposition & sub-Gaussian ranking tail proxy."""

from __future__ import annotations

from typing import Dict

import numpy as np


def verify_three_term_decomposition(
    d_z: np.ndarray,
    d_hat_hm: np.ndarray,
    d_h: np.ndarray,
    d_inf: np.ndarray,
) -> Dict[str, float]:
    """Numerically verify exact triangle inequality: |d_Z - d_inf| <= |d_Z - d_hat_HM| + |d_hat_HM - d_H| + |d_H - d_inf|."""
    lhs = np.abs(np.asarray(d_z, dtype=np.float64) - np.asarray(d_inf, dtype=np.float64))
    e_repr = np.abs(np.asarray(d_z, dtype=np.float64) - np.asarray(d_hat_hm, dtype=np.float64))
    e_mc = np.abs(np.asarray(d_hat_hm, dtype=np.float64) - np.asarray(d_h, dtype=np.float64))
    e_hist = np.abs(np.asarray(d_h, dtype=np.float64) - np.asarray(d_inf, dtype=np.float64))
    rhs = e_repr + e_mc + e_hist
    return {
        "max_violation": float(np.max(lhs - rhs)),
        "mean_total_error": float(np.mean(lhs)),
        "mean_repr_error": float(np.mean(e_repr)),
        "mean_mc_error": float(np.mean(e_mc)),
        "mean_history_truncation_error": float(np.mean(e_hist)),
        "inequality_holds": bool(np.all(lhs <= rhs + 1e-12)),
    }


def empirical_ranking_tail_check(
    dist_reps: np.ndarray,
    ref_dist: np.ndarray,
    n_triplets: int = 3000,
    seed: int = 42,
    group_ids: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compare empirical ranking flip rate against empirical sub-Gaussian variance-proxy bound exp(-Delta^2 / (2 v))."""
    R, N, _ = dist_reps.shape
    rng = np.random.default_rng(int(seed))
    if group_ids is not None:
        i_list, j_list, k_list = [], [], []
        uniq = np.unique(group_ids)
        per_g = max(1, (n_triplets + len(uniq) - 1) // len(uniq))
        for g in uniq:
            idx = np.where(group_ids == g)[0]
            if len(idx) < 3:
                continue
            ii = rng.choice(idx, size=per_g * 2, replace=True)
            jj = rng.choice(idx, size=per_g * 2, replace=True)
            kk = rng.choice(idx, size=per_g * 2, replace=True)
            ok = (ii != jj) & (ii != kk) & (jj != kk)
            i_list.append(ii[ok][:per_g])
            j_list.append(jj[ok][:per_g])
            k_list.append(kk[ok][:per_g])
        i, j, k = np.concatenate(i_list), np.concatenate(j_list), np.concatenate(k_list)
    else:
        i = rng.integers(0, N, size=n_triplets)
        j = rng.integers(0, N, size=n_triplets)
        k = rng.integers(0, N, size=n_triplets)
        ok = (i != j) & (i != k) & (j != k)
        i, j, k = i[ok], j[ok], k[ok]

    d_ij_ref = ref_dist[i, j]
    d_ik_ref = ref_dist[i, k]
    # Orient so true Delta_ijk = d_ik_ref - d_ij_ref > 0
    swap = d_ij_ref > d_ik_ref
    j2 = np.where(swap, k, j)
    k2 = np.where(swap, j, k)
    delta = ref_dist[i, k2] - ref_dist[i, j2]
    pos = delta > 1e-8
    i, j2, k2, delta = i[pos], j2[pos], k2[pos], delta[pos]

    # Error eps_ijk^{(r)} = (d_hat_ij - d_ij) - (d_hat_ik - d_ik)
    eps_reps = (dist_reps[:, i, j2] - ref_dist[i, j2][None, :]) - (dist_reps[:, i, k2] - ref_dist[i, k2][None, :])
    v_emp = np.var(eps_reps, axis=0, ddof=1)  # empirical variance proxy per triplet
    emp_flip_prob = np.mean(eps_reps > delta[None, :], axis=0)
    sg_bound = np.exp(-(delta**2) / np.maximum(2.0 * v_emp, 1e-12))

    return {
        "n_triplets": int(delta.size),
        "mean_true_margin": float(np.mean(delta)),
        "mean_empirical_flip_rate": float(np.mean(emp_flip_prob)),
        "mean_subgaussian_proxy_bound": float(np.mean(sg_bound)),
        "fraction_within_proxy_bound": float(np.mean(emp_flip_prob <= sg_bound + 1e-6)),
    }
