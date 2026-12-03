"""Phase 4: Conditional distribution metrics (W1, Sliced W1, Energy Distance) & proper probabilistic forecast scores."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.spatial.distance import cdist

from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pair, make_fixed_unit_projections


def _weighted_1d_w1(x: np.ndarray, wx: np.ndarray, y: np.ndarray) -> float:
    """Exact 1D Wasserstein-1 between weighted empirical measure (x, wx) and uniform empirical measure y."""
    ix = np.argsort(x)
    iy = np.argsort(y)
    xs, wxs = x[ix], wx[ix]
    ys = y[iy]
    wys = np.full(ys.size, 1.0 / float(ys.size), dtype=np.float64)

    all_vals = np.concatenate([xs, ys])
    all_vals.sort()
    # Evaluate exact CDF integral sum |F_x(v) - F_y(v)| dv over consecutive sorted support points
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    mids = all_vals[:-1] + 0.5 * deltas
    cdf_x = np.cumsum(wxs)
    cdf_y = np.cumsum(wys)
    fx = np.where(np.searchsorted(xs, mids, side="right") == 0, 0.0, cdf_x[np.clip(np.searchsorted(xs, mids, side="right") - 1, 0, xs.size - 1)])
    fy = np.where(np.searchsorted(ys, mids, side="right") == 0, 0.0, cdf_y[np.clip(np.searchsorted(ys, mids, side="right") - 1, 0, ys.size - 1)])
    return float(np.sum(np.abs(fx - fy) * deltas))


def compute_conditional_distribution_metrics(
    retrieved_futures: np.ndarray,
    weights: np.ndarray,
    oracle_eval_futures: np.ndarray,
    scales: np.ndarray,
    n_projections: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Compare retrieved conditional distributions P_hat(Y|X_q, C_q) against independent Oracle test clouds P(Y|X_q, C_q).

    Only valid on synthetic Oracle benchmarks where ground-truth conditional clouds exist!
    Args:
        retrieved_futures: [N_q, K, T, D]
        weights: [N_q, K] summing to 1
        oracle_eval_futures: [N_q, M_eval, T, D]
        scales: [D] variable standardization scale
    """
    nq, k, T, D = retrieved_futures.shape
    m_eval = oracle_eval_futures.shape[1]
    td = T * D
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, None, :]
    inv_sqrt_td = 1.0 / np.sqrt(float(td))

    ret_flat = (retrieved_futures * inv_s).reshape(nq, k, td).astype(np.float64)
    ora_flat = (oracle_eval_futures * inv_s).reshape(nq, m_eval, td).astype(np.float64)
    projs = make_fixed_unit_projections(td, max_projections=n_projections, seed=seed).astype(np.float64)
    rng = np.random.default_rng(int(seed))

    w1_list, sw1_list, ed_list = [], [], []
    # Resample M_eval draws from P_hat for exact-LSA Conditional W1 comparison on equal support size
    m_w1 = min(m_eval, 64)
    for q in range(nq):
        wq = weights[q]
        rq = ret_flat[q]  # [K, TD]
        oq = ora_flat[q]  # [M_eval, TD]

        # 1. Conditional W1 (exact LSA between m_w1 draws from weighted P_hat and m_w1 Oracle draws)
        idx_draw = rng.choice(k, size=m_w1, replace=True, p=wq)
        w1_list.append(exact_w1_pair(rq[idx_draw], oq[:m_w1], normalize_dim=True))

        # 2. Exact weighted Sliced W1 across fixed unit projections
        pr_r = rq @ projs.T  # [K, L]
        pr_o = oq @ projs.T  # [M_eval, L]
        sw_q = np.mean([_weighted_1d_w1(pr_r[:, l], wq, pr_o[:, l]) for l in range(projs.shape[0])])
        sw1_list.append(float(sw_q))

        # 3. Exact weighted Energy Distance: sqrt(max(2 E||X-Y|| - E||X-X'|| - E||Y-Y'||, 0))
        d_ro = cdist(rq, oq, metric="euclidean") * inv_sqrt_td
        d_rr = cdist(rq, rq, metric="euclidean") * inv_sqrt_td
        d_oo = cdist(oq, oq, metric="euclidean") * inv_sqrt_td
        cross = float(np.sum(wq[:, None] * d_ro) / float(m_eval))
        within_r = float(wq @ d_rr @ wq)
        within_o = float(np.sum(d_oo) / max(float(m_eval * (m_eval - 1)), 1.0))
        ed_list.append(float(np.sqrt(max(2.0 * cross - within_r - within_o, 0.0))))

    return {
        "conditional_w1": float(np.mean(w1_list)),
        "conditional_sliced_w1": float(np.mean(sw1_list)),
        "conditional_energy_distance": float(np.mean(ed_list)),
    }


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cdf = np.cumsum(w)
    idx = int(np.searchsorted(cdf, float(q), side="left"))
    return float(v[min(idx, v.size - 1)])


def compute_probabilistic_forecast_scores(
    retrieved_futures: np.ndarray,
    weights: np.ndarray,
    observed_futures: np.ndarray,
    scales: np.ndarray,
    variogram_p: float = 0.5,
) -> Dict[str, float]:
    """Compute strictly proper multivariate & marginal probabilistic forecast scores against realized Y_q.

    Valid on BOTH Oracle benchmarks and real-world datasets (never fabricates Oracle Conditional W1!).
    Metrics: Energy Score, Variogram Score (p=0.5), Empirical CRPS, 80%/90% Coverage, Width, Calibration Error.
    """
    nq, k, T, D = retrieved_futures.shape
    td = T * D
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, None, :]
    inv_sqrt_td = 1.0 / np.sqrt(float(td))

    ret_s = (retrieved_futures * inv_s).astype(np.float64)            # [N_q, K, T, D]
    obs_s = (observed_futures[:, None, :, :] * inv_s)[:, 0, :, :].astype(np.float64)  # [N_q, T, D]

    es_list, vs_list, crps_list = [], [], []
    cov80_list, wid80_list, cov90_list, wid90_list = [], [], [], []

    # Subsample 24 coordinates across (T, D) for tractable O(24^2) Variogram Score
    vario_idx = np.linspace(0, td - 1, min(24, td), dtype=np.int64)

    for q in range(nq):
        wq = weights[q]                          # [K]
        rq_flat = ret_s[q].reshape(k, td)        # [K, TD]
        yq_flat = obs_s[q].reshape(td)           # [TD]

        # 1. Energy Score (strictly proper multivariate score, lower is better)
        d_ry = np.linalg.norm(rq_flat - yq_flat[None, :], axis=1) * inv_sqrt_td
        d_rr = cdist(rq_flat, rq_flat, metric="euclidean") * inv_sqrt_td
        es_list.append(float(np.dot(wq, d_ry) - 0.5 * (wq @ d_rr @ wq)))

        # 2. Variogram Score (p=0.5, sensitive to temporal & cross-variable covariance, lower is better)
        rv = rq_flat[:, vario_idx]  # [K, V]
        yv = yq_flat[vario_idx]     # [V]
        y_diff = np.abs(yv[:, None] - yv[None, :]) ** variogram_p
        r_diff = np.abs(rv[:, :, None] - rv[:, None, :]) ** variogram_p  # [K, V, V]
        e_r_diff = np.tensordot(wq, r_diff, axes=(0, 0))
        iu = np.triu_indices(len(vario_idx), k=1)
        vs_list.append(float(np.mean((y_diff[iu] - e_r_diff[iu]) ** 2)))

        # 3. Empirical CRPS averaged across all (T, D) marginals (lower is better)
        abs_ry = np.abs(rq_flat - yq_flat[None, :])  # [K, TD]
        term1 = np.dot(wq, abs_ry)                   # [TD]
        # Weighted pairwise L1 along each coordinate
        abs_rr = np.abs(rq_flat[:, None, :] - rq_flat[None, :, :])  # [K, K, TD]
        ww = np.outer(wq, wq)
        term2 = np.tensordot(ww, abs_rr, axes=([0, 1], [0, 1]))     # [TD]
        crps_list.append(float(np.mean(term1 - 0.5 * term2)))

        # 4. Quantile Coverage & Interval Width (80% and 90% central intervals)
        c80, w80, c90, w90 = [], [], [], []
        for coord in range(td):
            vals = rq_flat[:, coord]
            yt = yq_flat[coord]
            lo80, hi80 = _weighted_quantile(vals, wq, 0.10), _weighted_quantile(vals, wq, 0.90)
            lo90, hi90 = _weighted_quantile(vals, wq, 0.05), _weighted_quantile(vals, wq, 0.95)
            c80.append(float(lo80 <= yt <= hi80))
            w80.append(float(hi80 - lo80))
            c90.append(float(lo90 <= yt <= hi90))
            w90.append(float(hi90 - lo90))
        cov80_list.append(float(np.mean(c80)))
        wid80_list.append(float(np.mean(w80)))
        cov90_list.append(float(np.mean(c90)))
        wid90_list.append(float(np.mean(w90)))

    emp_cov80 = float(np.mean(cov80_list))
    emp_cov90 = float(np.mean(cov90_list))
    return {
        "energy_score": float(np.mean(es_list)),
        "variogram_score": float(np.mean(vs_list)),
        "crps": float(np.mean(crps_list)),
        "coverage_80": emp_cov80,
        "width_80": float(np.mean(wid80_list)),
        "cal_error_80": abs(emp_cov80 - 0.80),
        "coverage_90": emp_cov90,
        "width_90": float(np.mean(wid90_list)),
        "cal_error_90": abs(emp_cov90 - 0.90),
    }
