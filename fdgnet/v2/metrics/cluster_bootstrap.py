"""Condition-Group Cluster Bootstrap for 95% confidence intervals and paired ablation comparisons."""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np


def cluster_bootstrap_ci(
    group_values: Mapping[int, float] | Sequence[float],
    repetitions: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Resample Condition Groups with replacement to compute mean, SE, and percentile CI."""
    if isinstance(group_values, Mapping):
        vals = [float(v) for v in group_values.values() if np.isfinite(v)]
    else:
        vals = [float(v) for v in group_values if np.isfinite(v)]

    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_groups": 0,
        }
    if arr.size == 1:
        v = float(arr[0])
        return {"mean": v, "std": 0.0, "ci_low": v, "ci_high": v, "n_groups": 1}

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(repetitions), arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = 1.0 - float(confidence_level)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n_groups": int(arr.size),
    }


def paired_cluster_bootstrap(
    group_values_a: Mapping[int, float],
    group_values_b: Mapping[int, float],
    repetitions: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired group-level cluster bootstrap for (A - B) across shared Condition Groups."""
    shared = sorted(
        g
        for g in set(group_values_a.keys()).intersection(group_values_b.keys())
        if np.isfinite(group_values_a[g]) and np.isfinite(group_values_b[g])
    )
    if not shared:
        return {
            "diff_mean": float("nan"),
            "diff_std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value_two_sided": float("nan"),
            "n_groups": 0,
        }

    diffs = np.array([float(group_values_a[g]) - float(group_values_b[g]) for g in shared], dtype=np.float64)
    if diffs.size == 1:
        v = float(diffs[0])
        return {
            "diff_mean": v,
            "diff_std": 0.0,
            "ci_low": v,
            "ci_high": v,
            "p_value_two_sided": float("nan"),
            "n_groups": 1,
        }

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, diffs.size, size=(int(repetitions), diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    alpha = 1.0 - float(confidence_level)

    # Two-sided bootstrap p-value testing H0: E[A - B] = 0
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return {
        "diff_mean": float(diffs.mean()),
        "diff_std": float(diffs.std(ddof=1)),
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "p_value_two_sided": p_two,
        "n_groups": int(diffs.size),
    }
