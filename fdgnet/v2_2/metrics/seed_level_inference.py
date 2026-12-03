"""Phase 0: Seed-level exact paired inference, unified hierarchical bootstrap, and Holm multiple testing.

Fixes V2.1 statistical audit issues:
1. Primary independent experimental unit is strictly the Training Seed (Delta_s = M_A,s - M_B,s).
2. Replaces bootstrap pseudo-p-values and naive group-level sign-flips with exact 2^S seed-level
   sign-flip permutation tests (explicitly noting the sign-symmetry / exchangeability assumption
   under H0) plus exact Wilcoxon signed-rank sensitivity analysis.
3. Computes paired Cohen's d_z strictly across the S independent training seeds.
4. Keeps two-level paired hierarchical bootstrap (Seed -> Condition Group) solely for CI/SE,
   recomputing the exact same statistical functional (e.g., Pooled Within-C Spearman).
5. Explicitly labels S <= 5 experiments as exploratory (since two-sided exact 2^5 test has
   minimum achievable p = 2/32 = 0.0625 > 0.05).
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import wilcoxon

from fdgnet.v2_1.metrics.conditional_geometry import pooled_within_c_spearman_from_tables


def format_p_value(p: float) -> str:
    """Format p-values cleanly, never displaying p = 0.000."""
    if not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"


def exact_seed_sign_flip_test(
    deltas: Sequence[float],
    exact_max_n: int = 14,
    mc_permutations: int = 20000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact two-sided paired sign-flip permutation test at the independent Training Seed level.

    Null hypothesis H0: Under exchangeability / sign-symmetry of paired seed differences Delta_s,
    P(Delta_s) = P(-Delta_s) independently across s = 1, ..., S.
    For S <= 14, enumerates all 2^S sign assignments exactly (2^10 = 1024 for 10 seeds; 2^5 = 32 for 5 seeds).
    """
    arr = np.asarray([float(x) for x in deltas if np.isfinite(x)], dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n_seeds": 0,
            "mean_diff": float("nan"),
            "std_diff": float("nan"),
            "cohens_dz_seed": float("nan"),
            "p_sign_flip": float("nan"),
            "min_achievable_p": float("nan"),
            "p_wilcoxon": float("nan"),
            "n_combinations": 0,
            "is_exact": True,
            "evidence_tier": "invalid",
            "assumption": "Sign-symmetry / exchangeability of paired seed differences Delta_s under H0.",
        }

    obs_mean = float(np.mean(arr))
    std_diff = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    cohens_dz = float(obs_mean / max(std_diff, 1e-12)) if n > 1 else float("nan")

    if n <= exact_max_n:
        n_comb = 1 << n
        # Vectorized enumeration of all 2^n sign assignments
        ints = np.arange(n_comb, dtype=np.uint32)[:, None]
        bits = (ints >> np.arange(n, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        perm_means = (signs @ arr) / float(n)
        extreme = int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
        p_sign_flip = float(extreme / n_comb)
        # Minimum possible two-sided p-value when all signs match (+...+) or (-...-)
        min_p = float(2.0 / n_comb)
        is_exact = True
    else:
        rng = np.random.default_rng(int(seed))
        signs = rng.choice([-1.0, 1.0], size=(int(mc_permutations), n))
        perm_means = (signs @ arr) / float(n)
        extreme = int(np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-12))
        p_sign_flip = float((extreme + 1) / (int(mc_permutations) + 1))
        min_p = float(1.0 / (int(mc_permutations) + 1))
        n_comb = int(mc_permutations)
        is_exact = False

    # Wilcoxon signed-rank sensitivity analysis
    if n >= 2 and np.any(np.abs(arr) > 1e-12):
        try:
            w_res = wilcoxon(arr, zero_method="wilcox", alternative="two-sided", method="exact")
            p_wilcoxon = float(w_res.pvalue)
        except Exception:
            w_res = wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
            p_wilcoxon = float(w_res.pvalue)
    else:
        p_wilcoxon = 1.0 if n >= 1 else float("nan")

    evidence_tier = "confirmatory" if n >= 10 else ("exploratory" if n >= 3 else "insufficient")
    return {
        "n_seeds": n,
        "mean_diff": obs_mean,
        "std_diff": std_diff,
        "cohens_dz_seed": cohens_dz,
        "p_sign_flip": p_sign_flip,
        "p_sign_flip_formatted": format_p_value(p_sign_flip),
        "min_achievable_p": min_p,
        "p_wilcoxon": p_wilcoxon,
        "p_wilcoxon_formatted": format_p_value(p_wilcoxon),
        "n_combinations": int(n_comb),
        "is_exact": bool(is_exact),
        "evidence_tier": evidence_tier,
        "assumption": "Sign-symmetry / exchangeability of paired seed differences Delta_s under H0.",
    }


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down family-wise error rate adjustment preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = [(i, float(p)) for i, p in enumerate(p_values)]
    valid = [(i, p) for i, p in indexed if np.isfinite(p)]
    k = len(valid)
    adjusted = [float("nan")] * m
    if k == 0:
        return adjusted

    valid.sort(key=lambda x: x[1])
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(valid):
        val = min(1.0, p * (k - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def hierarchical_bootstrap_ci(
    seed_group_tables: Sequence[Mapping[int, Tuple[np.ndarray, np.ndarray]]],
    repetitions: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-level hierarchical cluster bootstrap (Seed -> Condition Group) for Pooled Within-C Spearman CI.

    Point estimate and 95% CI use the exact same pooled Spearman functional.
    """
    n_seeds = len(seed_group_tables)
    if n_seeds == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan")}

    seed_lists: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    all_tables: List[Tuple[np.ndarray, np.ndarray]] = []
    per_seed_pooled: List[float] = []
    for tbl_map in seed_group_tables:
        g_list = [tbl_map[g] for g in sorted(tbl_map.keys())]
        seed_lists.append(g_list)
        all_tables.extend(g_list)
        per_seed_pooled.append(pooled_within_c_spearman_from_tables(g_list))

    point = pooled_within_c_spearman_from_tables(all_tables)
    if not np.isfinite(point):
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan")}

    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(repetitions), dtype=np.float64)
    for b in range(int(repetitions)):
        s_draw = rng.integers(0, n_seeds, size=n_seeds)
        drawn: List[Tuple[np.ndarray, np.ndarray]] = []
        for s_idx in s_draw:
            g_list = seed_lists[int(s_idx)]
            if g_list:
                g_draw = rng.integers(0, len(g_list), size=len(g_list))
                for g_idx in g_draw:
                    drawn.append(g_list[int(g_idx)])
        boots[b] = pooled_within_c_spearman_from_tables(drawn)

    valid = boots[np.isfinite(boots)]
    alpha = 1.0 - float(confidence_level)
    valid_seed = [v for v in per_seed_pooled if np.isfinite(v)]
    return {
        "point": float(point),
        "seed_mean": float(np.mean(valid_seed)) if valid_seed else float("nan"),
        "seed_std": float(np.std(valid_seed, ddof=1)) if len(valid_seed) > 1 else 0.0,
        "boot_se": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "ci_low": float(np.quantile(valid, alpha / 2.0)) if valid.size > 0 else float("nan"),
        "ci_high": float(np.quantile(valid, 1.0 - alpha / 2.0)) if valid.size > 0 else float("nan"),
        "n_seeds": int(n_seeds),
        "n_total_groups": int(len(all_tables)),
    }


def paired_seed_comparison_pooled_spearman(
    seed_group_tables_a: Sequence[Mapping[int, Tuple[np.ndarray, np.ndarray]]],
    seed_group_tables_b: Sequence[Mapping[int, Tuple[np.ndarray, np.ndarray]]],
    bootstrap_reps: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unified V2.2 paired comparison for Pooled Within-C Spearman:
    - Exact 2^S seed-level sign-flip permutation test + Wilcoxon signed-rank on per-seed Delta_s.
    - Seed-level Cohen's d_z across the S independent training seeds.
    - Paired two-level hierarchical bootstrap (Seed -> Condition Group) for pooled-difference CI.
    """
    n_seeds = min(len(seed_group_tables_a), len(seed_group_tables_b))
    paired_seed_lists: List[List[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]] = []
    all_a: List[Tuple[np.ndarray, np.ndarray]] = []
    all_b: List[Tuple[np.ndarray, np.ndarray]] = []
    per_seed_deltas: List[float] = []
    per_seed_a: List[float] = []
    per_seed_b: List[float] = []

    for s_idx in range(n_seeds):
        ma = seed_group_tables_a[s_idx]
        mb = seed_group_tables_b[s_idx]
        shared_g = sorted(set(ma.keys()).intersection(mb.keys()))
        s_pairs = []
        sa_list, sb_list = [], []
        for g in shared_g:
            ta, tb = ma[g], mb[g]
            s_pairs.append((ta, tb))
            sa_list.append(ta)
            sb_list.append(tb)
            all_a.append(ta)
            all_b.append(tb)
        paired_seed_lists.append(s_pairs)
        ra = pooled_within_c_spearman_from_tables(sa_list)
        rb = pooled_within_c_spearman_from_tables(sb_list)
        if np.isfinite(ra) and np.isfinite(rb):
            per_seed_a.append(float(ra))
            per_seed_b.append(float(rb))
            per_seed_deltas.append(float(ra - rb))

    pt_a = pooled_within_c_spearman_from_tables(all_a)
    pt_b = pooled_within_c_spearman_from_tables(all_b)
    pooled_diff = float(pt_a - pt_b) if (np.isfinite(pt_a) and np.isfinite(pt_b)) else float("nan")

    # Exact seed-level null-hypothesis test
    test_res = exact_seed_sign_flip_test(per_seed_deltas, seed=seed)

    # Paired two-level hierarchical bootstrap strictly for CI & SE of pooled_diff
    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(int(bootstrap_reps), dtype=np.float64)
    for b in range(int(bootstrap_reps)):
        s_draw = rng.integers(0, n_seeds, size=n_seeds) if n_seeds > 0 else []
        drawn_a: List[Tuple[np.ndarray, np.ndarray]] = []
        drawn_b: List[Tuple[np.ndarray, np.ndarray]] = []
        for s_idx in s_draw:
            s_pairs = paired_seed_lists[int(s_idx)]
            if s_pairs:
                g_draw = rng.integers(0, len(s_pairs), size=len(s_pairs))
                for g_idx in g_draw:
                    ta, tb = s_pairs[int(g_idx)]
                    drawn_a.append(ta)
                    drawn_b.append(tb)
        ra = pooled_within_c_spearman_from_tables(drawn_a)
        rb = pooled_within_c_spearman_from_tables(drawn_b)
        boot_diffs[b] = ra - rb if (np.isfinite(ra) and np.isfinite(rb)) else float("nan")

    valid = boot_diffs[np.isfinite(boot_diffs)]
    alpha = 1.0 - float(confidence_level)
    return {
        "pooled_a": float(pt_a),
        "pooled_b": float(pt_b),
        "pooled_diff": pooled_diff,
        "seed_mean_diff": test_res["mean_diff"],
        "seed_std_diff": test_res["std_diff"],
        "cohens_dz_seed": test_res["cohens_dz_seed"],
        "ci_low": float(np.quantile(valid, alpha / 2.0)) if valid.size > 0 else float("nan"),
        "ci_high": float(np.quantile(valid, 1.0 - alpha / 2.0)) if valid.size > 0 else float("nan"),
        "boot_se": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "p_sign_flip": test_res["p_sign_flip"],
        "p_sign_flip_formatted": test_res["p_sign_flip_formatted"],
        "min_achievable_p": test_res["min_achievable_p"],
        "p_wilcoxon": test_res["p_wilcoxon"],
        "p_wilcoxon_formatted": test_res["p_wilcoxon_formatted"],
        "n_seeds": test_res["n_seeds"],
        "n_total_groups": int(len(all_a)),
        "evidence_tier": test_res["evidence_tier"],
        "per_seed_deltas": per_seed_deltas,
    }


def paired_seed_comparison_group_metric(
    seed_group_a: Sequence[Mapping[int, float]],
    seed_group_b: Sequence[Mapping[int, float]],
    bootstrap_reps: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Unified V2.2 paired comparison for group-additive metrics (Within-C P@K, Local W1@K, Group-wise rho).

    Primary unit = Training Seed (Delta_s = mean_g M_A,s,g - mean_g M_B,s,g).
    """
    n_seeds = min(len(seed_group_a), len(seed_group_b))
    per_seed_group_diffs: List[np.ndarray] = []
    per_seed_deltas: List[float] = []
    all_a, all_b = [], []

    for s_idx in range(n_seeds):
        ma = seed_group_a[s_idx]
        mb = seed_group_b[s_idx]
        shared_g = sorted(
            g for g in set(ma.keys()).intersection(mb.keys()) if np.isfinite(ma[g]) and np.isfinite(mb[g])
        )
        if shared_g:
            va = np.array([float(ma[g]) for g in shared_g], dtype=np.float64)
            vb = np.array([float(mb[g]) for g in shared_g], dtype=np.float64)
            d_arr = va - vb
            per_seed_group_diffs.append(d_arr)
            per_seed_deltas.append(float(np.mean(d_arr)))
            all_a.extend(va.tolist())
            all_b.extend(vb.tolist())

    test_res = exact_seed_sign_flip_test(per_seed_deltas, seed=seed)

    k_s = len(per_seed_group_diffs)
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(bootstrap_reps), dtype=np.float64)
    for b in range(int(bootstrap_reps)):
        if k_s == 0:
            boot_means[b] = float("nan")
            continue
        s_draw = rng.integers(0, k_s, size=k_s)
        acc = []
        for si in s_draw:
            da = per_seed_group_diffs[int(si)]
            g_draw = rng.integers(0, da.size, size=da.size)
            acc.append(float(da[g_draw].mean()))
        boot_means[b] = float(np.mean(acc))

    valid = boot_means[np.isfinite(boot_means)]
    alpha = 1.0 - float(confidence_level)
    return {
        "mean_a": float(np.mean(all_a)) if all_a else float("nan"),
        "mean_b": float(np.mean(all_b)) if all_b else float("nan"),
        "seed_mean_diff": test_res["mean_diff"],
        "seed_std_diff": test_res["std_diff"],
        "cohens_dz_seed": test_res["cohens_dz_seed"],
        "ci_low": float(np.quantile(valid, alpha / 2.0)) if valid.size > 0 else float("nan"),
        "ci_high": float(np.quantile(valid, 1.0 - alpha / 2.0)) if valid.size > 0 else float("nan"),
        "boot_se": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "p_sign_flip": test_res["p_sign_flip"],
        "p_sign_flip_formatted": test_res["p_sign_flip_formatted"],
        "min_achievable_p": test_res["min_achievable_p"],
        "p_wilcoxon": test_res["p_wilcoxon"],
        "p_wilcoxon_formatted": test_res["p_wilcoxon_formatted"],
        "n_seeds": test_res["n_seeds"],
        "n_total_groups": int(len(all_a)),
        "evidence_tier": test_res["evidence_tier"],
        "per_seed_deltas": per_seed_deltas,
    }


def run_phase0_calibration_simulation(
    n_trials: int = 300,
    n_seeds: int = 10,
    n_groups_per_seed: int = 8,
    true_effect_h1: float = 0.25,
    seed_effect_sd: float = 0.14,
    group_noise_sd: float = 0.10,
    bootstrap_reps: int = 400,
    seed: int = 42,
) -> Dict[str, Any]:
    """Validate V2.2 Seed-level exact sign-flip & hierarchical bootstrap under intra-seed clustering.

    Also measures naive group-level sign-flip Type-I error under the exact same intra-seed correlation
    to quantify why V2.1's group-level sign-flip was anti-conservative.
    """
    rng = np.random.default_rng(int(seed))
    null_reject_seed_sf = 0
    null_reject_wilcoxon = 0
    null_reject_naive_group_sf = 0
    h1_reject_seed_sf = 0
    h1_reject_wilcoxon = 0
    ci_covers_h1 = 0
    ci_covers_h0 = 0

    for t in range(int(n_trials)):
        # Clustered H0: true mean = 0, but strong intra-seed correlation (seed_effect_sd)
        seed_re_h0 = rng.normal(0.0, seed_effect_sd, size=(n_seeds, 1))
        grp_eps_h0 = rng.normal(0.0, group_noise_sd, size=(n_seeds, n_groups_per_seed))
        diffs_h0 = seed_re_h0 + grp_eps_h0  # [S, G]

        # Seed-level exact test
        s_deltas_h0 = diffs_h0.mean(axis=1)
        res_h0 = exact_seed_sign_flip_test(s_deltas_h0, seed=seed + t)
        if res_h0["p_sign_flip"] < 0.05:
            null_reject_seed_sf += 1
        if res_h0["p_wilcoxon"] < 0.05:
            null_reject_wilcoxon += 1

        # Naive V2.1-style group-level sign-flip (treats S*G groups as independent)
        flat_h0 = diffs_h0.ravel()
        obs_g = abs(float(flat_h0.mean()))
        g_signs = rng.choice([-1.0, 1.0], size=(500, flat_h0.size))
        p_naive = float((np.sum(np.abs((g_signs @ flat_h0) / flat_h0.size) >= obs_g - 1e-12) + 1) / 501)
        if p_naive < 0.05:
            null_reject_naive_group_sf += 1

        # Hierarchical bootstrap CI coverage on H0
        ga_h0 = [{g: float(diffs_h0[s, g]) for g in range(n_groups_per_seed)} for s in range(n_seeds)]
        gb_zero = [{g: 0.0 for g in range(n_groups_per_seed)} for _ in range(n_seeds)]
        boot_h0 = paired_seed_comparison_group_metric(ga_h0, gb_zero, bootstrap_reps=bootstrap_reps, seed=seed + t)
        if boot_h0["ci_low"] <= 0.0 <= boot_h0["ci_high"]:
            ci_covers_h0 += 1

        # Clustered H1: true mean = true_effect_h1
        seed_re_h1 = rng.normal(true_effect_h1, seed_effect_sd, size=(n_seeds, 1))
        grp_eps_h1 = rng.normal(0.0, group_noise_sd, size=(n_seeds, n_groups_per_seed))
        diffs_h1 = seed_re_h1 + grp_eps_h1
        s_deltas_h1 = diffs_h1.mean(axis=1)
        res_h1 = exact_seed_sign_flip_test(s_deltas_h1, seed=seed + 10000 + t)
        if res_h1["p_sign_flip"] < 0.05:
            h1_reject_seed_sf += 1
        if res_h1["p_wilcoxon"] < 0.05:
            h1_reject_wilcoxon += 1

        ga_h1 = [{g: float(diffs_h1[s, g]) for g in range(n_groups_per_seed)} for s in range(n_seeds)]
        boot_h1 = paired_seed_comparison_group_metric(ga_h1, gb_zero, bootstrap_reps=bootstrap_reps, seed=seed + 10000 + t)
        if boot_h1["ci_low"] <= true_effect_h1 <= boot_h1["ci_high"]:
            ci_covers_h1 += 1

    icc = (seed_effect_sd**2) / (seed_effect_sd**2 + group_noise_sd**2)
    return {
        "n_trials": int(n_trials),
        "n_seeds": int(n_seeds),
        "n_groups_per_seed": int(n_groups_per_seed),
        "intra_seed_icc": float(icc),
        "true_effect_h1": float(true_effect_h1),
        "h0_type1_error_seed_sign_flip": float(null_reject_seed_sf / n_trials),
        "h0_type1_error_wilcoxon": float(null_reject_wilcoxon / n_trials),
        "h0_type1_error_naive_group_sign_flip": float(null_reject_naive_group_sf / n_trials),
        "h1_power_seed_sign_flip": float(h1_reject_seed_sf / n_trials),
        "h1_power_wilcoxon": float(h1_reject_wilcoxon / n_trials),
        "hierarchical_ci95_coverage_h0": float(ci_covers_h0 / n_trials),
        "hierarchical_ci95_coverage_h1": float(ci_covers_h1 / n_trials),
    }
