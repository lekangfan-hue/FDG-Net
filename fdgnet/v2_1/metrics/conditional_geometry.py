"""Unified V2.1 Conditional Geometry metrics aligning point estimates and group-resampled CIs."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

from fdgnet.v2.metrics.conditional_geometry import (
    CONST_EPS,
    compute_global_spearman,
    compute_within_condition_precision_at_k,
    pairwise_l2,
)


def extract_within_group_pair_tables(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    group_ids: np.ndarray,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Extract (d_z_pairs, d_oracle_pairs) strictly for pairs inside each Condition Group."""
    d_z = pairwise_l2(embeddings)
    d_o = np.asarray(oracle_w1, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    tables: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for g in np.unique(gids):
        idx = np.where(gids == g)[0]
        if len(idx) < 2:
            continue
        ti = np.triu_indices(len(idx), k=1)
        tables[int(g)] = (
            d_z[np.ix_(idx, idx)][ti].astype(np.float64),
            d_o[np.ix_(idx, idx)][ti].astype(np.float64),
        )
    return tables


def pooled_within_c_spearman_from_tables(
    group_tables: Sequence[Tuple[np.ndarray, np.ndarray]]
) -> float:
    """Compute exact pooled Within-Condition Spearman from a list of group pair tuples."""
    if not group_tables:
        return float("nan")
    z_all = np.concatenate([t[0] for t in group_tables], axis=0)
    o_all = np.concatenate([t[1] for t in group_tables], axis=0)
    if z_all.size < 2 or float(np.std(z_all)) < CONST_EPS or float(np.std(o_all)) < CONST_EPS:
        return float("nan")
    val = float(spearmanr(z_all, o_all).statistic)
    return val if np.isfinite(val) else float("nan")


def compute_unified_within_c_geometry(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    group_ids: np.ndarray,
    precision_ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, Any]:
    """Compute Global, Pooled Within-C, and supplementary Group-wise Within-C metrics cleanly."""
    g_sp = compute_global_spearman(embeddings, oracle_w1)
    tables = extract_within_group_pair_tables(embeddings, oracle_w1, group_ids)

    pooled_val = pooled_within_c_spearman_from_tables(list(tables.values()))
    per_group_rho: Dict[int, float] = {}
    for gid, (zv, ov) in tables.items():
        if float(np.std(zv)) < CONST_EPS or float(np.std(ov)) < CONST_EPS:
            per_group_rho[gid] = float("nan")
        else:
            r = float(spearmanr(zv, ov).statistic)
            per_group_rho[gid] = r if np.isfinite(r) else float("nan")

    valid_group_rhos = [v for v in per_group_rho.values() if np.isfinite(v)]
    group_mean = float(np.mean(valid_group_rhos)) if valid_group_rhos else float("nan")
    group_std = float(np.std(valid_group_rhos, ddof=1)) if len(valid_group_rhos) > 1 else float("nan")

    pk = compute_within_condition_precision_at_k(
        embeddings, oracle_w1, group_ids, k_values=precision_ks
    )

    return {
        **g_sp,
        "pooled_within_c_spearman": pooled_val,
        "pooled_within_c_degenerate": not np.isfinite(pooled_val),
        "group_wise_within_c_spearman_mean": group_mean,
        "group_wise_within_c_spearman_std": group_std,
        "per_group_within_c_spearman": per_group_rho,
        "group_pair_tables": tables,
        **pk,
    }
