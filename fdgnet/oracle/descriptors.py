"""Oracle future-distribution statistical descriptors for the four Distribution Tokens."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.stats import rankdata


def _safe_corrcoef_1d(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    if denom < eps:
        return 0.0
    return float(np.clip(np.sum(xc * yc) / denom, -1.0, 1.0))


def _spearman_upper_tri(data: np.ndarray) -> np.ndarray:
    """Compute upper-triangular Spearman correlation across D variables for [N_obs, D]."""
    n_obs, d = data.shape
    ranks = np.empty_like(data, dtype=np.float64)
    for j in range(d):
        ranks[:, j] = rankdata(data[:, j])
    ranks -= ranks.mean(axis=0, keepdims=True)
    stds = np.sqrt(np.sum(ranks * ranks, axis=0))
    out = []
    for i in range(d):
        for j in range(i + 1, d):
            denom = stds[i] * stds[j]
            val = float(np.dot(ranks[:, i], ranks[:, j]) / denom) if denom > 1e-8 else 0.0
            out.append(np.clip(val, -1.0, 1.0))
    return np.asarray(out, dtype=np.float32)


def _get_fixed_projections(td_dim: int, num_projections: int, seed: int = 12345) -> np.ndarray:
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal(size=(td_dim, num_projections))
    norms = np.linalg.norm(proj, axis=0, keepdims=True)
    return (proj / np.maximum(norms, 1e-8)).astype(np.float64)


def compute_oracle_descriptors(
    future_samples: np.ndarray,
    scales: Optional[np.ndarray] = None,
    means: Optional[np.ndarray] = None,
    num_projections: int = 8,
    histogram_bins: int = 6,
    projection_seed: int = 12345,
) -> Dict[str, np.ndarray]:
    """Compute the four Oracle descriptor vectors from Monte Carlo futures [M, T, D].

    Returns dict with keys: 'location', 'temporal', 'coupling', 'tail_mode'.
    """
    arr = np.asarray(future_samples, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected future_samples [M, T, D], got {arr.shape}")
    M, T, D = arr.shape

    if means is not None:
        arr = arr - np.asarray(means, dtype=np.float64)[None, None, :]
    if scales is not None:
        s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
        arr = arr / s[None, None, :]

    # ------------------------------------------------------------------
    # 1. Location descriptors: mean, median, horizon-segmented centers, trend, robust midmean
    # ------------------------------------------------------------------
    t_third = max(T // 3, 1)
    t_two_third = max(2 * T // 3, t_third + 1)

    mean_all = arr.mean(axis=(0, 1))  # [D]
    median_all = np.median(arr, axis=(0, 1))  # [D]
    mean_early = arr[:, :t_third, :].mean(axis=(0, 1))  # [D]
    mean_mid = arr[:, t_third:t_two_third, :].mean(axis=(0, 1))  # [D]
    mean_late = arr[:, t_two_third:, :].mean(axis=(0, 1))  # [D]

    # Linear trend slope across horizon t = 0..T-1
    t_grid = np.linspace(-1.0, 1.0, T, dtype=np.float64)
    t_var = float(np.sum(t_grid * t_grid)) + 1e-8
    horizon_means = arr.mean(axis=0)  # [T, D]
    trend_slope = (t_grid[:, None] * (horizon_means - horizon_means.mean(axis=0, keepdims=True))).sum(axis=0) / t_var

    # Robust center: interquartile midmean (average of q25, q50, q75) at final half
    q25, q50, q75 = np.quantile(arr[:, t_third:, :], [0.25, 0.50, 0.75], axis=(0, 1))
    robust_center = (q25 + 2.0 * q50 + q75) / 4.0

    location_desc = np.concatenate(
        [mean_all, median_all, mean_early, mean_mid, mean_late, trend_slope, robust_center],
        axis=0,
    ).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. Temporal descriptors: autocorr, increment variance, variogram, volatility persistence
    # ------------------------------------------------------------------
    ac_lags = [1, min(2, max(T - 1, 1)), min(4, max(T - 1, 1))]
    ac_feats = []
    inc_var_feats = []
    for lag in ac_lags:
        if lag < T:
            x0 = arr[:, :-lag, :]
            x1 = arr[:, lag:, :]
            diff = x1 - x0
            inc_var = np.var(diff, axis=(0, 1))
            ac_d = np.array(
                [_safe_corrcoef_1d(x0[:, :, d].ravel(), x1[:, :, d].ravel()) for d in range(D)],
                dtype=np.float64,
            )
        else:
            inc_var = np.zeros(D, dtype=np.float64)
            ac_d = np.zeros(D, dtype=np.float64)
        ac_feats.append(ac_d)
        inc_var_feats.append(inc_var)

    # Variogram at lags 1, 3, 6: 0.5 * E[(Y_{t+h} - Y_t)^2]
    vario_lags = [1, min(3, max(T - 1, 1)), min(6, max(T - 1, 1))]
    vario_feats = []
    for lag in vario_lags:
        if lag < T:
            diff = arr[:, lag:, :] - arr[:, :-lag, :]
            vario = 0.5 * np.mean(diff * diff, axis=(0, 1))
        else:
            vario = np.zeros(D, dtype=np.float64)
        vario_feats.append(vario)

    # Volatility persistence: lag-1 autocorr of squared step-1 increments + horizon std ratio
    if T >= 3:
        sq_inc = (arr[:, 1:, :] - arr[:, :-1, :]) ** 2
        vol_pers = np.array(
            [
                _safe_corrcoef_1d(sq_inc[:, :-1, d].ravel(), sq_inc[:, 1:, d].ravel())
                for d in range(D)
            ],
            dtype=np.float64,
        )
    else:
        vol_pers = np.zeros(D, dtype=np.float64)

    # Conditional std trajectory (early vs late dispersion)
    std_early = arr[:, :t_third, :].std(axis=0).mean(axis=0)
    std_late = arr[:, t_two_third:, :].std(axis=0).mean(axis=0)

    temporal_desc = np.concatenate(
        ac_feats + inc_var_feats + vario_feats + [vol_pers, std_early, std_late],
        axis=0,
    ).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Coupling descriptors: cross-variable Spearman, early/late coupling, cross-lag corr
    # ------------------------------------------------------------------
    all_obs = arr.reshape(M * T, D)
    spearman_all = _spearman_upper_tri(all_obs)

    t_half = max(T // 2, 1)
    spearman_early = _spearman_upper_tri(arr[:, :t_half, :].reshape(M * t_half, D))
    spearman_late = _spearman_upper_tri(arr[:, t_half:, :].reshape(M * (T - t_half), D))

    # Cross-lag correlation corr(Y_{t, i}, Y_{t+1, j}) for i != j
    cross_lag = []
    if T >= 2:
        prev_obs = arr[:, :-1, :].reshape(M * (T - 1), D)
        next_obs = arr[:, 1:, :].reshape(M * (T - 1), D)
        for i in range(D):
            for j in range(D):
                if i != j:
                    cross_lag.append(_safe_corrcoef_1d(prev_obs[:, i], next_obs[:, j]))
    else:
        cross_lag = [0.0] * (D * max(D - 1, 0))
    cross_lag_arr = np.asarray(cross_lag, dtype=np.float32)

    coupling_desc = np.concatenate(
        [spearman_all, spearman_early, spearman_late, cross_lag_arr],
        axis=0,
    ).astype(np.float32)

    # ------------------------------------------------------------------
    # 4. Tail-Mode descriptors: quantiles, tail probabilities, kurtosis ratio, random projections
    # ------------------------------------------------------------------
    # Compute quantiles across MC ensemble at each horizon step, then average over horizon
    q05_h = np.quantile(arr, 0.05, axis=0).mean(axis=0)  # [D]
    q50_h = np.quantile(arr, 0.50, axis=0).mean(axis=0)  # [D]
    q95_h = np.quantile(arr, 0.95, axis=0).mean(axis=0)  # [D]
    q05_end = np.quantile(arr[:, -1, :], 0.05, axis=0)  # [D]
    q50_end = np.quantile(arr[:, -1, :], 0.50, axis=0)  # [D]
    q95_end = np.quantile(arr[:, -1, :], 0.95, axis=0)  # [D]

    # Centered standardized residuals within the conditional ensemble for scale-free tail shape
    ens_mean = arr.mean(axis=0, keepdims=True)
    ens_std = np.maximum(arr.std(axis=0, keepdims=True), 1e-4)
    z_ens = (arr - ens_mean) / ens_std

    upper_tail_prob = (z_ens > 1.645).mean(axis=(0, 1))
    lower_tail_prob = (z_ens < -1.645).mean(axis=(0, 1))
    extreme_tail_prob = (np.abs(z_ens) > 2.2).mean(axis=(0, 1))

    # Quantile-based tail heaviness ratio (q95 - q05) / (q75 - q25) (Gaussian ~ 2.44, t_3 > 2.9)
    q05_z, q25_z, q75_z, q95_z = np.quantile(z_ens, [0.05, 0.25, 0.75, 0.95], axis=0)
    iqr_z = np.maximum(q75_z - q25_z, 1e-3)
    tail_ratio = np.clip((q95_z - q05_z) / iqr_z, 0.0, 10.0).mean(axis=0)

    # Fixed random projections of full trajectory [M, T*D] -> [M, P]
    flat_traj = arr.reshape(M, T * D)
    proj_mat = _get_fixed_projections(T * D, num_projections, seed=projection_seed)
    projected = flat_traj @ proj_mat  # [M, P]

    bin_edges = np.linspace(-3.5, 3.5, histogram_bins + 1)
    proj_feats = []
    for p_idx in range(num_projections):
        vals = projected[:, p_idx]
        hist, _ = np.histogram(vals, bins=bin_edges, density=False)
        hist = hist.astype(np.float64) / max(float(M), 1.0)
        # Standardized skewness and bimodality coefficient proxy (Sarle's b = (skew^2 + 1) / kurt)
        v_mean = float(np.mean(vals))
        v_std = float(np.std(vals))
        if v_std > 1e-6:
            vn = (vals - v_mean) / v_std
            skew = float(np.clip(np.mean(vn**3), -5.0, 5.0))
            kurt = float(np.clip(np.mean(vn**4), 1.0, 20.0))
            bimod = float(np.clip((skew * skew + 1.0) / max(kurt, 1.0), 0.0, 1.0))
        else:
            skew = 0.0
            bimod = 0.0
        proj_feats.append(np.concatenate([hist, [v_mean, v_std, skew, bimod]], axis=0))

    tail_mode_desc = np.concatenate(
        [
            q05_h,
            q50_h,
            q95_h,
            q05_end,
            q50_end,
            q95_end,
            upper_tail_prob,
            lower_tail_prob,
            extreme_tail_prob,
            tail_ratio,
        ]
        + proj_feats,
        axis=0,
    ).astype(np.float32)

    return {
        "location": np.nan_to_num(location_desc, nan=0.0, posinf=0.0, neginf=0.0),
        "temporal": np.nan_to_num(temporal_desc, nan=0.0, posinf=0.0, neginf=0.0),
        "coupling": np.nan_to_num(coupling_desc, nan=0.0, posinf=0.0, neginf=0.0),
        "tail_mode": np.nan_to_num(tail_mode_desc, nan=0.0, posinf=0.0, neginf=0.0),
    }


def compute_batch_oracle_descriptors(
    mc_futures: np.ndarray,
    scales: Optional[np.ndarray] = None,
    means: Optional[np.ndarray] = None,
    num_projections: int = 8,
    histogram_bins: int = 6,
    projection_seed: int = 12345,
) -> Dict[str, np.ndarray]:
    """Compute descriptors for a batch of N contexts with MC futures [N, M, T, D]."""
    n = mc_futures.shape[0]
    collected: Dict[str, list[np.ndarray]] = {
        "location": [],
        "temporal": [],
        "coupling": [],
        "tail_mode": [],
    }
    for i in range(n):
        d = compute_oracle_descriptors(
            mc_futures[i],
            scales=scales,
            means=means,
            num_projections=num_projections,
            histogram_bins=histogram_bins,
            projection_seed=projection_seed,
        )
        for k in collected:
            collected[k].append(d[k])
    return {k: np.stack(v, axis=0).astype(np.float32) for k, v in collected.items()}
