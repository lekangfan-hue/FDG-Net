"""Statistical validation checks for all 4 V2 Oracle mechanisms and Condition-only analytic W1."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy.stats import kurtosis

from fdgnet.oracle.empirical_w1 import compute_pairwise_w1_matrix
from fdgnet.v2.oracle.conditional_sampler import sample_batch_conditional_futures
from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle, OracleSpec
from fdgnet.v2.oracle.oracle_metrics import compute_posterior_diagnostics
from fdgnet.v2.oracle.state_posterior import compute_state_posterior


def validate_mechanism_statistics(
    mechanism: str,
    n_per_state: int = 120,
    seed: int = 42,
) -> Dict[str, Any]:
    """Empirically verify statistical properties and exact posterior identifiability for a mechanism."""
    spec = OracleSpec(mechanism=mechanism, dependency_mode="joint")
    oracle = HistoryStateOracle(spec)
    rng = np.random.default_rng(seed)

    per_state_stats: Dict[str, Any] = {}
    all_hist = []
    all_states = []

    for k in range(oracle.K):
        h = oracle.sample_history(state=k, n_trajectories=n_per_state, rng=rng)  # [N, H, D]
        all_hist.append(h)
        all_states.append(np.full(n_per_state, k, dtype=np.int64))

        # Marginal mean & variance across all steps & variables
        marg_mean = float(np.mean(h))
        marg_var = float(np.var(h))
        per_var_var = np.var(h, axis=(0, 1))

        # Lag-1 autocorrelation
        ac1 = float(
            np.mean(
                [
                    np.corrcoef(h[:, :-1, d].ravel(), h[:, 1:, d].ravel())[0, 1]
                    for d in range(oracle.D)
                ]
            )
        )

        # Cross-variable off-diagonal correlation on residuals
        phi = oracle._state_phi(k)
        res = (h[:, 1:, :] - phi * h[:, :-1, :]) / np.sqrt(max(1.0 - phi * phi, 1e-12))
        flat_res = res.reshape(-1, oracle.D)
        corr_mat = np.corrcoef(flat_res, rowvar=False)
        off_corr = float(np.mean(corr_mat[~np.eye(oracle.D, dtype=bool)]))

        # Heavy-tail metrics (never kurtosis alone: also q95, q99, tail exceedance P(|e| > 2.5))
        e_flat = flat_res.ravel()
        ex_kurt = float(kurtosis(e_flat, fisher=True))
        q95 = float(np.quantile(np.abs(e_flat), 0.95))
        q99 = float(np.quantile(np.abs(e_flat), 0.99))
        tail_exc_25 = float(np.mean(np.abs(e_flat) > 2.5))
        tail_exc_30 = float(np.mean(np.abs(e_flat) > 3.0))

        # Multimodal metric: Sarle's bimodality coeff + density dip ratio P(|e| < 0.25)
        e_std = e_flat / (np.std(e_flat) + 1e-8)
        skew = float(np.mean(e_std**3))
        kurt_raw = float(np.mean(e_std**4))
        bimodality = float((skew * skew + 1.0) / max(kurt_raw, 1e-6))
        center_mass = float(np.mean(np.abs(e_flat) < 0.25))

        per_state_stats[f"state_{k}"] = {
            "marginal_mean": marg_mean,
            "marginal_var": marg_var,
            "per_var_var_min": float(np.min(per_var_var)),
            "per_var_var_max": float(np.max(per_var_var)),
            "lag1_autocorr": ac1,
            "innov_offdiag_corr": off_corr,
            "innov_excess_kurtosis": ex_kurt,
            "innov_abs_q95": q95,
            "innov_abs_q99": q99,
            "innov_tail_exceed_2.5": tail_exc_25,
            "innov_tail_exceed_3.0": tail_exc_30,
            "innov_bimodality_coeff": bimodality,
            "innov_center_mass_0.25": center_mass,
        }

    histories = np.concatenate(all_hist, axis=0)
    true_states = np.concatenate(all_states, axis=0)
    posteriors = compute_state_posterior(oracle, histories)
    post_diag = compute_posterior_diagnostics(posteriors, true_states, num_states=oracle.K)

    return {
        "mechanism": mechanism,
        "per_state_stats": per_state_stats,
        "posterior_diagnostics": post_diag,
    }


def validate_condition_only_analytic_w1(
    seed: int = 42,
    n_groups: int = 4,
    anchors_per_group: int = 6,
    mc_samples: int = 32,
) -> Dict[str, float]:
    """Verify Condition-only CRN empirical W1 matches analytic ||mu(C)-mu(C')|| and is 0 within-group."""
    spec = OracleSpec(mechanism="temporal", dependency_mode="condition_only")
    oracle = HistoryStateOracle(spec)
    rng = np.random.default_rng(seed)

    n = n_groups * anchors_per_group
    histories = np.zeros((n, oracle.H, oracle.D), dtype=np.float32)
    conditions = np.zeros((n, oracle.q), dtype=np.float32)
    group_ids = np.zeros((n,), dtype=np.int64)

    idx = 0
    for g in range(n_groups):
        c1 = float(rng.uniform(-1.0, 1.0))
        for j in range(anchors_per_group):
            s = j % oracle.K
            histories[idx] = oracle.sample_history(s, 1, rng)[0]
            conditions[idx, 0] = c1
            group_ids[idx] = g
            idx += 1

    scales = np.ones(oracle.D, dtype=np.float64)
    mc_a = sample_batch_conditional_futures(
        oracle,
        histories,
        conditions,
        n_mc=mc_samples,
        stream_seed=seed + 1001,
        use_crn_for_condition_only=True,
    )
    emp_w1 = compute_pairwise_w1_matrix(mc_a, scales=scales, method="exact_lsa")
    ana_w1 = oracle.analytic_condition_only_w1(conditions, scales=scales)

    within_mask = (group_ids[:, None] == group_ids[None, :]) & (~np.eye(n, dtype=bool))
    between_mask = group_ids[:, None] != group_ids[None, :]

    return {
        "max_abs_diff_vs_analytic": float(np.max(np.abs(emp_w1 - ana_w1))),
        "mean_abs_diff_vs_analytic": float(np.mean(np.abs(emp_w1 - ana_w1))),
        "within_group_max_w1": float(np.max(emp_w1[within_mask])),
        "between_group_mean_w1": float(np.mean(emp_w1[between_mask])),
    }
