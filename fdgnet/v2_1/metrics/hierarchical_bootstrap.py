"""Two-level Hierarchical Cluster Bootstrap (Training Seed -> Condition Group) with unified estimator."""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from fdgnet.v2_1.metrics.conditional_geometry import pooled_within_c_spearman_from_tables


def hierarchical_bootstrap_pooled_spearman(
    seed_group_tables: Sequence[Mapping[int, Tuple[np.ndarray, np.ndarray]]],
    repetitions: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-level bootstrap (Seed -> Condition Group) recomputing exact Pooled Within-C Spearman.

    Point estimate and 95% CI correspond to the EXACT SAME pooled statistical functional!
    """
    n_seeds = len(seed_group_tables)
    if n_seeds == 0:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan")}

    # Point estimate: exact pooled Spearman across all seeds & groups
    all_tables: List[Tuple[np.ndarray, np.ndarray]] = []
    seed_lists: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    for tbl_map in seed_group_tables:
        g_list = [tbl_map[g] for g in sorted(tbl_map.keys())]
        seed_lists.append(g_list)
        all_tables.extend(g_list)

    point = pooled_within_c_spearman_from_tables(all_tables)
    if not np.isfinite(point):
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan")}

    rng = np.random.default_rng(int(seed))
    boot_vals = np.empty(int(repetitions), dtype=np.float64)
    for b in range(int(repetitions)):
        sampled_seeds = rng.integers(0, n_seeds, size=n_seeds)
        drawn_tables: List[Tuple[np.ndarray, np.ndarray]] = []
        for s_idx in sampled_seeds:
            g_list = seed_lists[int(s_idx)]
            n_g = len(g_list)
            if n_g == 0:
                continue
            sampled_groups = rng.integers(0, n_g, size=n_g)
            for g_idx in sampled_groups:
                drawn_tables.append(g_list[int(g_idx)])
        boot_vals[b] = pooled_within_c_spearman_from_tables(drawn_tables)

    valid = boot_vals[np.isfinite(boot_vals)]
    if valid.size == 0:
        return {"point": point, "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan")}

    alpha = 1.0 - float(confidence_level)
    return {
        "point": float(point),
        "boot_mean": float(valid.mean()),
        "se": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "ci_low": float(np.quantile(valid, alpha / 2.0)),
        "ci_high": float(np.quantile(valid, 1.0 - alpha / 2.0)),
        "n_seeds": int(n_seeds),
        "n_total_groups": int(len(all_tables)),
    }


def paired_hierarchical_bootstrap_pooled_spearman(
    seed_group_tables_a: Sequence[Mapping[int, Tuple[np.ndarray, np.ndarray]]],
    seed_group_tables_b: Sequence[Mapping[int, Tuple[np.ndarray, np.ndarray]]],
    repetitions: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired two-level bootstrap (Seed -> Condition Group) for pooled_spearman(A) - pooled_spearman(B).

    Strictly uses identical resampled (seed, group) indices for A and B on every replicate.
    """
    n_seeds = min(len(seed_group_tables_a), len(seed_group_tables_b))
    if n_seeds == 0:
        return {
            "diff_point": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "cohens_dz": float("nan"),
        }

    paired_seed_lists: List[List[Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]]] = []
    all_a, all_b = [], []
    group_diffs_for_dz: List[float] = []

    for s_idx in range(n_seeds):
        map_a = seed_group_tables_a[s_idx]
        map_b = seed_group_tables_b[s_idx]
        shared_g = sorted(set(map_a.keys()).intersection(map_b.keys()))
        s_pairs = []
        for g in shared_g:
            ta, tb = map_a[g], map_b[g]
            s_pairs.append((ta, tb))
            all_a.append(ta)
            all_b.append(tb)
            ra = pooled_within_c_spearman_from_tables([ta])
            rb = pooled_within_c_spearman_from_tables([tb])
            if np.isfinite(ra) and np.isfinite(rb):
                group_diffs_for_dz.append(ra - rb)
        paired_seed_lists.append(s_pairs)

    pt_a = pooled_within_c_spearman_from_tables(all_a)
    pt_b = pooled_within_c_spearman_from_tables(all_b)
    if not (np.isfinite(pt_a) and np.isfinite(pt_b)):
        return {
            "diff_point": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "cohens_dz": float("nan"),
        }

    diff_point = pt_a - pt_b
    rng = np.random.default_rng(int(seed))
    boot_diffs = np.empty(int(repetitions), dtype=np.float64)

    for b in range(int(repetitions)):
        sampled_seeds = rng.integers(0, n_seeds, size=n_seeds)
        drawn_a: List[Tuple[np.ndarray, np.ndarray]] = []
        drawn_b: List[Tuple[np.ndarray, np.ndarray]] = []
        for s_idx in sampled_seeds:
            s_pairs = paired_seed_lists[int(s_idx)]
            n_g = len(s_pairs)
            if n_g == 0:
                continue
            sampled_groups = rng.integers(0, n_g, size=n_g)
            for g_idx in sampled_groups:
                ta, tb = s_pairs[int(g_idx)]
                drawn_a.append(ta)
                drawn_b.append(tb)
        ra = pooled_within_c_spearman_from_tables(drawn_a)
        rb = pooled_within_c_spearman_from_tables(drawn_b)
        boot_diffs[b] = ra - rb if (np.isfinite(ra) and np.isfinite(rb)) else float("nan")

    valid = boot_diffs[np.isfinite(boot_diffs)]
    if valid.size == 0:
        return {
            "diff_point": float(diff_point),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "cohens_dz": float("nan"),
        }

    alpha = 1.0 - float(confidence_level)
    # Continuity-corrected bootstrap p-value: never equals exact 0.0
    n_v = float(valid.size)
    p_le = (float(np.sum(valid <= 0.0)) + 1.0) / (n_v + 1.0)
    p_ge = (float(np.sum(valid >= 0.0)) + 1.0) / (n_v + 1.0)
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

    dz_arr = np.asarray(group_diffs_for_dz, dtype=np.float64)
    cohens_dz = (
        float(dz_arr.mean() / max(dz_arr.std(ddof=1), 1e-8))
        if dz_arr.size > 1
        else float("nan")
    )

    return {
        "diff_point": float(diff_point),
        "se": float(valid.std(ddof=1)) if valid.size > 1 else 0.0,
        "ci_low": float(np.quantile(valid, alpha / 2.0)),
        "ci_high": float(np.quantile(valid, 1.0 - alpha / 2.0)),
        "p_value": p_two,
        "cohens_dz": cohens_dz,
        "n_seeds": int(n_seeds),
        "n_total_groups": int(len(all_a)),
    }


def hierarchical_bootstrap_group_metric(
    seed_group_values: Sequence[Mapping[int, float]],
    repetitions: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-level bootstrap (Seed -> Condition Group) for group-additive metrics (P@K, Local W1, Group-wise rho)."""
    n_seeds = len(seed_group_values)
    seed_arrays: List[np.ndarray] = []
    all_vals: List[float] = []
    for m in seed_group_values:
        arr = np.array([float(v) for v in m.values() if np.isfinite(v)], dtype=np.float64)
        if arr.size > 0:
            seed_arrays.append(arr)
            all_vals.extend(arr.tolist())

    if not seed_arrays:
        return {"point": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "se": float("nan")}

    point = float(np.mean(all_vals))
    k_s = len(seed_arrays)
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(repetitions), dtype=np.float64)

    for b in range(int(repetitions)):
        s_draw = rng.integers(0, k_s, size=k_s)
        acc = []
        for s_idx in s_draw:
            arr = seed_arrays[int(s_idx)]
            g_draw = rng.integers(0, arr.size, size=arr.size)
            acc.append(float(arr[g_draw].mean()))
        boot_means[b] = float(np.mean(acc))

    alpha = 1.0 - float(confidence_level)
    return {
        "point": point,
        "se": float(boot_means.std(ddof=1)) if repetitions > 1 else 0.0,
        "ci_low": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n_seeds": int(k_s),
        "n_total_groups": int(len(all_vals)),
    }
