"""Global & Within-Condition geometry metrics with strict degeneracy detection and tie-aware Precision@K."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


CONST_EPS = 1e-10


def pairwise_l2(embeddings: np.ndarray) -> np.ndarray:
    emb = np.asarray(embeddings, dtype=np.float64)
    d = cdist(emb, emb, metric="euclidean")
    np.fill_diagonal(d, 0.0)
    return d


def compute_global_spearman(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
) -> Dict[str, Any]:
    """Compute Global Spearman rho(d_Z, W1) across all unique pairs i < j."""
    d_z = pairwise_l2(embeddings)
    d_o = np.asarray(oracle_w1, dtype=np.float64)
    triu = np.triu_indices(d_o.shape[0], k=1)
    z_p = d_z[triu]
    o_p = d_o[triu]

    if float(np.std(o_p)) < CONST_EPS:
        return {
            "global_spearman": float("nan"),
            "global_degenerate": True,
            "global_degenerate_reason": "constant_oracle_w1",
        }
    if float(np.std(z_p)) < CONST_EPS:
        return {
            "global_spearman": float("nan"),
            "global_degenerate": True,
            "global_degenerate_reason": "constant_embedding_distance",
        }

    res = spearmanr(z_p, o_p)
    val = float(res.statistic) if np.isfinite(res.statistic) else float("nan")
    return {
        "global_spearman": val,
        "global_degenerate": not np.isfinite(val),
        "global_degenerate_reason": "" if np.isfinite(val) else "nonfinite_spearman",
    }


def compute_within_condition_spearman(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    group_ids: np.ndarray,
) -> Dict[str, Any]:
    """Compute Within-Condition Spearman strictly over pairs (i, j) with group_id[i] == group_id[j].

    Reports NaN and degenerate=True whenever Oracle or embedding distances are constant within groups.
    Never injects artificial noise.
    """
    d_z = pairwise_l2(embeddings)
    d_o = np.asarray(oracle_w1, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    unique_groups = np.unique(gids)

    pooled_z: List[np.ndarray] = []
    pooled_o: List[np.ndarray] = []
    per_group_rho: Dict[int, float] = {}
    oracle_const_groups = 0
    emb_const_groups = 0

    for g in unique_groups:
        idx = np.where(gids == g)[0]
        if len(idx) < 2:
            continue
        sub_z = d_z[np.ix_(idx, idx)]
        sub_o = d_o[np.ix_(idx, idx)]
        ti = np.triu_indices(len(idx), k=1)
        zv = sub_z[ti]
        ov = sub_o[ti]
        pooled_z.append(zv)
        pooled_o.append(ov)

        if float(np.std(ov)) < CONST_EPS:
            oracle_const_groups += 1
            per_group_rho[int(g)] = float("nan")
        elif float(np.std(zv)) < CONST_EPS:
            emb_const_groups += 1
            per_group_rho[int(g)] = float("nan")
        else:
            r = spearmanr(zv, ov).statistic
            per_group_rho[int(g)] = float(r) if np.isfinite(r) else float("nan")

    all_z = np.concatenate(pooled_z, axis=0) if pooled_z else np.array([], dtype=np.float64)
    all_o = np.concatenate(pooled_o, axis=0) if pooled_o else np.array([], dtype=np.float64)

    n_groups = len(unique_groups)
    if all_o.size == 0 or float(np.std(all_o)) < CONST_EPS:
        return {
            "within_c_spearman": float("nan"),
            "within_c_group_mean_spearman": float("nan"),
            "within_c_degenerate": True,
            "within_c_degenerate_reason": "constant_within_group_oracle_w1",
            "per_group_spearman": per_group_rho,
            "n_groups": int(n_groups),
        }
    if float(np.std(all_z)) < CONST_EPS:
        return {
            "within_c_spearman": float("nan"),
            "within_c_group_mean_spearman": float("nan"),
            "within_c_degenerate": True,
            "within_c_degenerate_reason": "constant_within_group_embedding_distance",
            "per_group_spearman": per_group_rho,
            "n_groups": int(n_groups),
        }

    pooled_res = spearmanr(all_z, all_o).statistic
    pooled_val = float(pooled_res) if np.isfinite(pooled_res) else float("nan")
    valid_group_vals = [v for v in per_group_rho.values() if np.isfinite(v)]
    group_mean = float(np.mean(valid_group_vals)) if valid_group_vals else float("nan")

    return {
        "within_c_spearman": pooled_val,
        "within_c_group_mean_spearman": group_mean,
        "within_c_degenerate": not np.isfinite(pooled_val),
        "within_c_degenerate_reason": (
            ""
            if np.isfinite(pooled_val)
            else f"degenerate_groups(oracle={oracle_const_groups},emb={emb_const_groups})"
        ),
        "per_group_spearman": per_group_rho,
        "n_groups": int(n_groups),
    }


def _tie_aware_anchor_precision(
    model_dists: np.ndarray,
    oracle_dists: np.ndarray,
    k: int,
    tol: float = 1e-10,
) -> float:
    """Exact tie-aware Precision@K for one anchor over m candidate neighbors.

    - Oracle reference set includes all candidates within tol of the K-th smallest Oracle distance.
    - If model distances tie across the K-th rank boundary, computes the exact analytical expected
      overlap under uniform random tie-breaking (hypergeometric expectation), avoiding arbitrary
      index-order bias on constant embeddings (e.g., Condition-only input).
    """
    m = len(oracle_dists)
    k_eff = min(int(k), m)
    if k_eff <= 0:
        return float("nan")

    # Oracle tie-inclusive top-K mask
    o_sorted = np.sort(oracle_dists)
    o_thresh = o_sorted[k_eff - 1]
    oracle_top_mask = oracle_dists <= (o_thresh + tol)

    # Model strict-below-threshold vs tied-at-threshold partition
    m_sorted = np.sort(model_dists)
    m_thresh = m_sorted[k_eff - 1]
    strict_mask = model_dists < (m_thresh - tol)
    tie_mask = np.abs(model_dists - m_thresh) <= tol

    n_strict = int(np.sum(strict_mask))
    n_strict_hits = int(np.sum(strict_mask & oracle_top_mask))
    remaining = k_eff - n_strict

    if remaining <= 0:
        return float(n_strict_hits) / float(k_eff)

    n_tie = int(np.sum(tie_mask))
    n_tie_hits = int(np.sum(tie_mask & oracle_top_mask))
    expected_tie_hits = float(remaining) * (float(n_tie_hits) / max(float(n_tie), 1.0))
    return (float(n_strict_hits) + expected_tie_hits) / float(k_eff)


def compute_within_condition_precision_at_k(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    group_ids: np.ndarray,
    k_values: Sequence[int] = (1, 3, 5),
) -> Dict[str, Any]:
    """Compute tie-aware Within-Condition Precision@K restricted strictly to same Condition Group."""
    d_z = pairwise_l2(embeddings)
    d_o = np.asarray(oracle_w1, dtype=np.float64)
    gids = np.asarray(group_ids, dtype=np.int64)
    unique_groups = np.unique(gids)

    out: Dict[str, Any] = {}
    for k in k_values:
        per_group_scores: Dict[int, float] = {}
        all_anchor_scores: List[float] = []
        degenerate_groups = 0

        for g in unique_groups:
            idx = np.where(gids == g)[0]
            if len(idx) < 2:
                continue
            sub_z = d_z[np.ix_(idx, idx)]
            sub_o = d_o[np.ix_(idx, idx)]
            ti = np.triu_indices(len(idx), k=1)
            # If Oracle distances inside the group are completely constant (e.g. condition_only),
            # top-K Oracle neighbors are undefined -> mark degenerate NaN
            if float(np.std(sub_o[ti])) < CONST_EPS:
                degenerate_groups += 1
                per_group_scores[int(g)] = float("nan")
                continue

            g_scores = []
            for local_i in range(len(idx)):
                mask = np.arange(len(idx)) != local_i
                score = _tie_aware_anchor_precision(sub_z[local_i, mask], sub_o[local_i, mask], k=int(k))
                g_scores.append(score)
                all_anchor_scores.append(score)
            per_group_scores[int(g)] = float(np.mean(g_scores))

        is_deg = len(all_anchor_scores) == 0
        out[f"within_c_precision@{k}"] = float("nan") if is_deg else float(np.mean(all_anchor_scores))
        out[f"within_c_precision@{k}_degenerate"] = is_deg
        out[f"within_c_precision@{k}_per_group"] = per_group_scores
    return out
