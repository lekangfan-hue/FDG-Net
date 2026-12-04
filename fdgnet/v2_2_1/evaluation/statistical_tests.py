"""Phase C & Section 7.2: Strictly Seed-Level Statistical Inference (Exact 2^S Sign-Flip, Paired t, Wilcoxon, Holm, Seed Bootstrap)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import ttest_1samp, wilcoxon

from fdgnet.v2_2.metrics.seed_level_inference import (
    exact_seed_sign_flip_test,
    format_p_value as format_p,
    holm_correction as holm_adjust,
)


def seed_level_bootstrap_ci(
    values: Sequence[float],
    repetitions: int = 4000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Resample strictly at the independent Training Seed level.

    Note: Per V2.2 Phase 0 calibration audit, percentile bootstrap with S=10 seeds achieves ~90%
    empirical coverage rather than exact asymptotic 95%; explicitly records sampling_unit='training_seed'.
    """
    arr = np.asarray([float(v) for v in values if np.isfinite(v)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "sampling_unit": "training_seed",
            "n_seeds": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(repetitions), n))
    boot_means = arr[idx].mean(axis=1)
    alpha = 1.0 - float(confidence_level)
    return {
        "sampling_unit": "training_seed",
        "n_seeds": n,
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if n > 1 else 0.0,
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "nominal_ci_level": float(confidence_level),
        "finite_sample_note": "Percentile seed bootstrap at S=10 exhibits ~90% finite-sample coverage (not exact 95%).",
    }


def seed_level_paired_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    bootstrap_reps: int = 4000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Complete Section 7.2 paired Seed-level test suite:
    - Seed-level paired difference Delta_s = M_{A,s} - M_{B,s}
    - Exact 2^S Sign-Flip Permutation Test (primary nonparametric test)
    - Paired t-test (supplementary)
    - Exact Wilcoxon Signed-Rank Test (supplementary)
    - Seed-level Bootstrap 95% CI & Paired Cohen's d_z
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    deltas = a - b
    n = int(deltas.size)

    sf = exact_seed_sign_flip_test(deltas, seed=seed)
    bci = seed_level_bootstrap_ci(deltas, repetitions=bootstrap_reps, seed=seed)

    if n >= 2 and float(np.std(deltas, ddof=1)) > 1e-12:
        t_res = ttest_1samp(deltas, popmean=0.0)
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue)
    else:
        t_stat = float("nan")
        p_ttest = 1.0 if n >= 1 else float("nan")

    return {
        "sampling_unit": "training_seed",
        "n_seeds": n,
        "evidence_tier": sf["evidence_tier"],
        "mean_a": float(a.mean()) if n > 0 else float("nan"),
        "mean_b": float(b.mean()) if n > 0 else float("nan"),
        "mean_diff": sf["mean_diff"],
        "std_diff": sf["std_diff"],
        "cohens_dz_seed": sf["cohens_dz_seed"],
        "ci_low": bci["ci_low"],
        "ci_high": bci["ci_high"],
        "p_sign_flip": sf["p_sign_flip"],
        "p_sign_flip_fmt": sf["p_sign_flip_formatted"],
        "min_achievable_p": sf["min_achievable_p"],
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "p_ttest_fmt": format_p(p_ttest),
        "p_wilcoxon": sf["p_wilcoxon"],
        "p_wilcoxon_fmt": sf["p_wilcoxon_formatted"],
        "n_sign_flip_combinations": sf["n_combinations"],
    }
