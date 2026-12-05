"""Hierarchical Statistical Inference Clustered by Data-Generation Seed (Section 9).

Strictly treats `data_seed` as the primary independent cluster unit (NEVER treats training seeds
sharing a single dataset as independent data-generation samples!).

Provides:
  - Cluster-level summary per data_seed + variance decomposition (sigma_data vs sigma_train)
  - Two-stage hierarchical cluster bootstrap 95% CI (resamples data_seed clusters, then training seeds within cluster)
  - Paired cluster-level exact sign-flip test (2^{n_data} exact combinations) & paired cluster t-test
  - Cluster-level Cohen's d_z and Holm-Bonferroni multiple testing correction
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "nan"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def hierarchical_cluster_bootstrap_ci(
    df_cells: pd.DataFrame,
    value_col: str,
    cluster_col: str = "data_seed",
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-stage hierarchical cluster bootstrap CI clustered by `data_seed`."""
    clusters = [g[value_col].dropna().to_numpy(dtype=np.float64) for _, g in df_cells.groupby(cluster_col)]
    clusters = [c for c in clusters if len(c) > 0]
    n_c = len(clusters)
    if n_c == 0:
        return {
            "mean": float("nan"), "std_total": float("nan"), "std_data_cluster": float("nan"),
            "std_train_within": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
            "n_clusters": 0, "n_total_runs": 0,
        }
    c_means = np.array([float(np.mean(c)) for c in clusters], dtype=np.float64)
    all_vals = np.concatenate(clusters)
    within_stds = [float(np.std(c, ddof=1)) for c in clusters if len(c) > 1]

    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        c_idx = rng.integers(0, n_c, size=n_c)
        draws = [float(np.mean(rng.choice(clusters[ci], size=len(clusters[ci]), replace=True))) for ci in c_idx]
        boot_means[b] = float(np.mean(draws))

    return {
        "mean": float(np.mean(c_means)),
        "std_total": float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 0.0,
        "std_data_cluster": float(np.std(c_means, ddof=1)) if n_c > 1 else 0.0,
        "std_train_within": float(np.mean(within_stds)) if within_stds else 0.0,
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n_clusters": int(n_c),
        "n_total_runs": int(len(all_vals)),
    }


def hierarchical_paired_comparison(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    value_col: str,
    cluster_col: str = "data_seed",
    unit_col: str = "train_seed",
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired hierarchical statistical comparison between method A and B clustered by `data_seed`."""
    merged = pd.merge(
        df_a[[cluster_col, unit_col, value_col]],
        df_b[[cluster_col, unit_col, value_col]],
        on=[cluster_col, unit_col],
        suffixes=("_a", "_b"),
    ).dropna()
    merged["diff"] = merged[f"{value_col}_a"] - merged[f"{value_col}_b"]

    # Primary independent cluster diffs (one summary value per independent data_seed!)
    c_grp = merged.groupby(cluster_col)["diff"]
    c_diffs = c_grp.mean().to_numpy(dtype=np.float64)
    c_a = merged.groupby(cluster_col)[f"{value_col}_a"].mean().to_numpy(dtype=np.float64)
    c_b = merged.groupby(cluster_col)[f"{value_col}_b"].mean().to_numpy(dtype=np.float64)
    n_c = len(c_diffs)

    mean_diff = float(np.mean(c_diffs)) if n_c > 0 else float("nan")
    std_c = float(np.std(c_diffs, ddof=1)) if n_c > 1 else 0.0
    dz_cluster = float(mean_diff / std_c) if std_c > 1e-12 else (float(np.sign(mean_diff)) * 99.0 if abs(mean_diff) > 1e-12 else 0.0)

    # Exact cluster-level sign-flip p-value (exact 2^{n_c} for n_c <= 14)
    if n_c == 0:
        p_sf, p_t, t_stat = float("nan"), float("nan"), float("nan")
    elif n_c <= 14:
        obs = abs(mean_diff)
        ge = 0
        total = 1 << n_c
        for signs in itertools.product((-1.0, 1.0), repeat=n_c):
            if abs(float(np.mean(np.asarray(signs) * c_diffs))) >= obs - 1e-12:
                ge += 1
        p_sf = float(ge / total)
        if std_c > 1e-12:
            t_res = stats.ttest_1samp(c_diffs, 0.0)
            t_stat, p_t = float(t_res.statistic), float(t_res.pvalue)
        else:
            t_stat, p_t = (0.0, 1.0) if abs(mean_diff) < 1e-12 else (float(np.sign(mean_diff) * 999.0), 0.0)
    else:
        rng = np.random.default_rng(int(seed))
        s = rng.choice([-1.0, 1.0], size=(10000, n_c))
        perm = np.abs((s * c_diffs[None, :]).mean(axis=1))
        p_sf = float((np.sum(perm >= abs(mean_diff) - 1e-12) + 1) / 10001)
        t_res = stats.ttest_1samp(c_diffs, 0.0)
        t_stat, p_t = float(t_res.statistic), float(t_res.pvalue)

    # Also compute cell-level paired bootstrap CI clustered by data_seed
    ci = hierarchical_cluster_bootstrap_ci(merged, "diff", cluster_col=cluster_col, n_boot=n_boot, seed=seed)

    # Cell-level mixed-effect style t-stat on all paired cells ONLY as secondary descriptive metric
    all_d = merged["diff"].to_numpy(dtype=np.float64)
    dz_all = float(np.mean(all_d) / np.std(all_d, ddof=1)) if len(all_d) > 1 and np.std(all_d, ddof=1) > 1e-12 else 0.0

    return {
        "cluster_unit": cluster_col,
        "n_data_clusters": int(n_c),
        "n_paired_runs": int(len(merged)),
        "mean_a": float(np.mean(c_a)) if n_c > 0 else float("nan"),
        "mean_b": float(np.mean(c_b)) if n_c > 0 else float("nan"),
        "mean_diff": mean_diff,
        "std_diff_cluster": std_c,
        "cohens_dz_cluster": dz_cluster,
        "cohens_dz_paired_cells": dz_all,
        "ci_low_cluster_boot": ci["ci_low"],
        "ci_high_cluster_boot": ci["ci_high"],
        "p_sign_flip_cluster": p_sf,
        "p_sign_flip_fmt": format_p(p_sf),
        "min_achievable_p_cluster": float(2.0 / (2**n_c)) if 0 < n_c <= 14 else float("nan"),
        "t_stat_cluster": t_stat,
        "p_ttest_cluster": p_t,
        "p_ttest_fmt": format_p(p_t),
        "n_clusters_positive": int(np.sum(c_diffs > 0)),
    }
