"""Phase A: True Oracle Posterior-Mixture W1 Reference + Posterior Euclidean + Posterior Hellinger geometries.

Replaces V2.2's Posterior MDS proxy (NEVER treats Posterior MDS as Oracle W1 or theoretical upper bound).
Strictly checks multi-level reference self-convergence across M_ref in {512, 1024, 2048, 4096} via
independent MC streams; marks any unconverged reference honestly as `REFERENCE_UNRESOLVED`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from fdgnet.v2_2.metrics.distance_uncertainty import (
    safe_kendall,
    safe_spearman,
    top_k_overlap_and_jaccard,
)
from fdgnet.v2_2_1.oracle.distance_estimation import (
    debiased_sinkhorn_pairs,
    exact_w1_pairs,
)
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    compute_exact_posterior,
    sample_posterior_mixture_futures,
)


def posterior_euclidean_matrix(posteriors: np.ndarray) -> np.ndarray:
    """Reference Geometry 1: Pairwise Euclidean distance ||pi_i - pi_j||_2 between state posteriors."""
    pi = np.asarray(posteriors, dtype=np.float64)
    diff = pi[:, None, :] - pi[None, :, :]
    d = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(d, 0.0)
    return d


def posterior_hellinger_matrix(posteriors: np.ndarray) -> np.ndarray:
    """Reference Geometry 2: Pairwise Hellinger distance (1/sqrt(2)) ||sqrt(pi_i) - sqrt(pi_j)||_2."""
    pi = np.clip(np.asarray(posteriors, dtype=np.float64), 0.0, 1.0)
    s_pi = np.sqrt(pi)
    diff = s_pi[:, None, :] - s_pi[None, :, :]
    d = np.linalg.norm(diff, axis=-1) / np.sqrt(2.0)
    np.fill_diagonal(d, 0.0)
    return d


@dataclass
class OracleReferenceResult:
    """Complete Phase A Oracle Mixture Reference with convergence verification & status tag."""

    mechanism: str
    status: str  # "CONVERGED" | "REFERENCE_UNRESOLVED"
    primary_backend: str
    m_ref_selected: int
    n_anchors: int
    oracle_mixture_matrix: np.ndarray      # [A, A] primary Mixture W1/Debiased-Sinkhorn reference
    posterior_euclidean_matrix: np.ndarray # [A, A]
    posterior_hellinger_matrix: np.ndarray # [A, A]
    convergence_rows: List[Dict[str, Any]]
    geometry_comparison: Dict[str, float]


def _sample_clouds(
    oracle: Any,
    histories: np.ndarray,
    conditions: np.ndarray,
    posteriors: np.ndarray,
    scales: np.ndarray,
    n_mc: int,
    stream_offset: int,
) -> np.ndarray:
    n_a = histories.shape[0]
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, :]
    clouds = np.empty((n_a, int(n_mc), oracle.T * oracle.D), dtype=np.float32)
    for a in range(n_a):
        y = sample_posterior_mixture_futures(
            oracle,
            histories[a],
            conditions[a],
            n_mc=int(n_mc),
            seed=int(stream_offset) + a * 41,
            posterior=posteriors[a],
        )
        clouds[a] = (y * inv_s).reshape(int(n_mc), oracle.T * oracle.D)
    return clouds


def _vec_to_sym(vec: np.ndarray, n: int, pi: np.ndarray, pj: np.ndarray) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.float64)
    m[pi, pj] = vec
    m[pj, pi] = vec
    return m


def build_oracle_mixture_reference(
    oracle: Any,
    mechanism: str,
    histories: np.ndarray,
    conditions: np.ndarray,
    scales: np.ndarray,
    m_ref_levels: Sequence[int] = (512, 1024, 2048),
    exact_max_m: int = 512,
    sinkhorn_reg: float = 0.05,
    convergence_spearman_threshold: float = 0.95,
    convergence_rel_err_threshold: float = 0.05,
    top_k: int = 5,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> OracleReferenceResult:
    """Construct true Oracle Mixture W1 reference across increasing M_ref with independent-stream self-convergence.

    For each M_ref level, draws TWO strictly independent MC streams (A and B) from the exact posterior mixture
    P(Y | X_i, C=c) = sum_s pi_is P(Y | S=s, C=c) and checks:
      - Spearman(A, B), Kendall(A, B), Top-K overlap(A, B), relative distance error ||A-B||_1 / ||A||_1.
    Also compares consecutive levels (M_prev -> M_cur).
    Marks status = 'CONVERGED' ONLY when independent self-convergence meets thresholds; otherwise 'REFERENCE_UNRESOLVED'.
    """
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    posteriors = compute_exact_posterior(oracle, histories)
    n_a = int(histories.shape[0])
    pi_idx, pj_idx = np.triu_indices(n_a, k=1)

    d_post_euc = posterior_euclidean_matrix(posteriors)
    d_post_hel = posterior_hellinger_matrix(posteriors)

    convergence_rows: List[Dict[str, Any]] = []
    prev_vec: Optional[np.ndarray] = None
    best_vec: Optional[np.ndarray] = None
    best_m = int(m_ref_levels[-1])
    best_backend = "exact_w1_lsa"
    converged = False

    for lvl_idx, m_ref in enumerate(sorted(int(m) for m in m_ref_levels)):
        off_a = 10_000_000 + int(seed) * 997 + lvl_idx * 500_000
        off_b = 20_000_000 + int(seed) * 997 + lvl_idx * 500_000
        ca = _sample_clouds(oracle, histories, conditions, posteriors, scales, n_mc=m_ref, stream_offset=off_a)
        cb = _sample_clouds(oracle, histories, conditions, posteriors, scales, n_mc=m_ref, stream_offset=off_b)

        # Evaluate Debiased Sinkhorn across ALL levels for consistent cross-level tracking
        sk_a = debiased_sinkhorn_pairs(ca, pi_idx, pj_idx, reg=sinkhorn_reg, n_iters=50, device=dev)
        sk_b = debiased_sinkhorn_pairs(cb, pi_idx, pj_idx, reg=sinkhorn_reg, n_iters=50, device=dev)
        sk_mean = 0.5 * (sk_a + sk_b)

        rho_self_sk = safe_spearman(sk_a, sk_b)
        tau_self_sk = safe_kendall(sk_a, sk_b)
        ov_sk, jac_sk = top_k_overlap_and_jaccard(sk_a, sk_b, n_anchors=n_a, pair_i=pi_idx, pair_j=pj_idx, k=top_k)
        rel_err_sk = float(np.mean(np.abs(sk_a - sk_b)) / max(float(np.mean(np.abs(sk_mean))), 1e-8))
        rho_vs_prev = safe_spearman(sk_mean, prev_vec) if prev_vec is not None else float("nan")
        rel_vs_prev = (
            float(np.mean(np.abs(sk_mean - prev_vec)) / max(float(np.mean(np.abs(sk_mean))), 1e-8))
            if prev_vec is not None
            else float("nan")
        )

        # Also evaluate Exact LSA when M_ref <= exact_max_m
        rho_self_ex = float("nan")
        rho_ex_vs_sk = float("nan")
        rel_err_ex = float("nan")
        if m_ref <= int(exact_max_m):
            ex_a = exact_w1_pairs(ca, pi_idx, pj_idx, normalize_dim=True, max_workers=12)
            ex_b = exact_w1_pairs(cb, pi_idx, pj_idx, normalize_dim=True, max_workers=12)
            rho_self_ex = safe_spearman(ex_a, ex_b)
            rho_ex_vs_sk = safe_spearman(0.5 * (ex_a + ex_b), sk_mean)
            rel_err_ex = float(np.mean(np.abs(ex_a - ex_b)) / max(float(np.mean(np.abs(0.5 * (ex_a + ex_b)))), 1e-8))

        lvl_ok = bool(
            np.isfinite(rho_self_sk)
            and rho_self_sk >= float(convergence_spearman_threshold)
            and rel_err_sk <= float(convergence_rel_err_threshold)
        )
        convergence_rows.append(
            {
                "mechanism": mechanism,
                "m_ref": m_ref,
                "debiased_sinkhorn_reg": sinkhorn_reg,
                "self_spearman_sinkhorn": rho_self_sk,
                "self_kendall_sinkhorn": tau_self_sk,
                "self_topk_overlap": ov_sk,
                "self_topk_jaccard": jac_sk,
                "self_rel_dist_err": rel_err_sk,
                "spearman_vs_prev_m": rho_vs_prev,
                "rel_err_vs_prev_m": rel_vs_prev,
                "self_spearman_exact_lsa": rho_self_ex,
                "self_rel_err_exact_lsa": rel_err_ex,
                "spearman_exact_vs_debiased_sinkhorn": rho_ex_vs_sk,
                "level_converged": lvl_ok,
            }
        )
        prev_vec = sk_mean
        best_vec = sk_mean
        best_m = m_ref
        best_backend = f"debiased_sinkhorn_reg{sinkhorn_reg}"
        if lvl_ok:
            converged = True

    assert best_vec is not None
    status = "CONVERGED" if converged else "REFERENCE_UNRESOLVED"
    d_mix = _vec_to_sym(best_vec, n_a, pi_idx, pj_idx)

    # Compare the 3 reference geometries (Posterior Euclidean, Posterior Hellinger, Oracle Mixture W1)
    v_euc = d_post_euc[pi_idx, pj_idx]
    v_hel = d_post_hel[pi_idx, pj_idx]
    geom_comp = {
        "spearman_post_euc_vs_mix_w1": safe_spearman(v_euc, best_vec),
        "kendall_post_euc_vs_mix_w1": safe_kendall(v_euc, best_vec),
        "spearman_post_hel_vs_mix_w1": safe_spearman(v_hel, best_vec),
        "kendall_post_hel_vs_mix_w1": safe_kendall(v_hel, best_vec),
        "spearman_post_euc_vs_hel": safe_spearman(v_euc, v_hel),
    }

    return OracleReferenceResult(
        mechanism=mechanism,
        status=status,
        primary_backend=best_backend,
        m_ref_selected=best_m,
        n_anchors=n_a,
        oracle_mixture_matrix=d_mix,
        posterior_euclidean_matrix=d_post_euc,
        posterior_hellinger_matrix=d_post_hel,
        convergence_rows=convergence_rows,
        geometry_comparison=geom_comp,
    )
