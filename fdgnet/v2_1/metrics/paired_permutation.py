"""Paired group-level sign-flip / permutation tests with paired Cohen's d_z and hierarchical CI."""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np


def paired_group_sign_flip_test(
    seed_group_a: Sequence[Mapping[int, float]],
    seed_group_b: Sequence[Mapping[int, float]],
    n_permutations: int = 10000,
    bootstrap_reps: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired group-level sign-flip permutation test + hierarchical CI + Cohen's d_z.

    Flips signs at the independent Condition-Group level (never treating individual anchor pairs as i.i.d.).
    Uses (count + 1) / (n_permutations + 1) so p-values are strictly positive and calibrated.
    """
    n_seeds = min(len(seed_group_a), len(seed_group_b))
    per_seed_diffs: List[np.ndarray] = []
    all_diffs: List[float] = []

    for s_idx in range(n_seeds):
        ma = seed_group_a[s_idx]
        mb = seed_group_b[s_idx]
        shared_g = sorted(
            g
            for g in set(ma.keys()).intersection(mb.keys())
            if np.isfinite(ma[g]) and np.isfinite(mb[g])
        )
        if shared_g:
            d_arr = np.array([float(ma[g]) - float(mb[g]) for g in shared_g], dtype=np.float64)
            per_seed_diffs.append(d_arr)
            all_diffs.extend(d_arr.tolist())

    if not all_diffs:
        return {
            "diff_mean": float("nan"),
            "diff_std": float("nan"),
            "cohens_dz": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "n_groups": 0,
            "n_seeds": 0,
        }

    diffs = np.asarray(all_diffs, dtype=np.float64)
    obs_mean = float(diffs.mean())
    diff_std = float(diffs.std(ddof=1)) if diffs.size > 1 else 0.0
    cohens_dz = obs_mean / max(diff_std, 1e-12) if diffs.size > 1 else float("nan")

    # Group-level sign-flip permutation test (vectorized)
    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(int(n_permutations), diffs.size))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    extreme = int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
    p_value = float((extreme + 1) / (int(n_permutations) + 1))

    # Hierarchical Seed -> Group paired bootstrap 95% CI
    k_s = len(per_seed_diffs)
    boot_means = np.empty(int(bootstrap_reps), dtype=np.float64)
    for b in range(int(bootstrap_reps)):
        s_draw = rng.integers(0, k_s, size=k_s)
        acc = []
        for si in s_draw:
            da = per_seed_diffs[int(si)]
            g_draw = rng.integers(0, da.size, size=da.size)
            acc.append(float(da[g_draw].mean()))
        boot_means[b] = float(np.mean(acc))

    alpha = 1.0 - float(confidence_level)
    return {
        "diff_mean": obs_mean,
        "diff_std": diff_std,
        "cohens_dz": float(cohens_dz),
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "p_value": p_value,
        "n_groups": int(diffs.size),
        "n_seeds": int(k_s),
    }
