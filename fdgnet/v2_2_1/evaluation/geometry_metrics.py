"""Phase C & D: Pre-registered Primary & Secondary Geometry Metrics (Within-Condition & Cross-Condition)."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy.spatial.distance import cdist

from fdgnet.v2.metrics.grouped_local_w1 import compute_within_condition_local_w1
from fdgnet.v2_1.metrics.conditional_geometry import compute_unified_within_c_geometry
from fdgnet.v2_2.metrics.distance_uncertainty import (
    pairwise_ordering_accuracy,
    safe_kendall,
    safe_spearman,
)


def compute_v221_geometry_metrics(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    group_ids: np.ndarray,
    mc_futures_eval: np.ndarray | None = None,
    w1_scales: np.ndarray | None = None,
    precision_ks: Sequence[int] = (1, 3, 5),
    local_w1_ks: Sequence[int] = (3, 5),
    compute_local_w1: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute pre-registered V2.2.1 Primary & Secondary geometry metrics.

    Pre-registered Primary Metrics (Section 7.3):
      1. within_c_spearman       (pooled within-condition Spearman)
      2. within_c_kendall        (pooled within-condition Kendall)
      3. within_c_pairwise_acc   (mean within-condition pairwise ranking accuracy)
      4. within_c_local_w1@3     (Local W1 retrieval error + gap vs Oracle)
    Secondary Metrics:
      - within_c_precision@3 / @5, cross_c_spearman, global_spearman.
    """
    geom = compute_unified_within_c_geometry(
        embeddings=embeddings,
        oracle_w1=oracle_w1,
        group_ids=group_ids,
        precision_ks=precision_ks,
    )
    tables = geom["group_pair_tables"]

    # Within-condition pooled Kendall and group-averaged pairwise ordering accuracy
    if tables:
        z_all = np.concatenate([t[0] for t in tables.values()])
        o_all = np.concatenate([t[1] for t in tables.values()])
        within_kendall = safe_kendall(z_all, o_all)
        pw_accs = [pairwise_ordering_accuracy(zv, ov) for zv, ov in tables.values()]
        within_pw_acc = float(np.nanmean(pw_accs)) if pw_accs else float("nan")
    else:
        within_kendall = float("nan")
        within_pw_acc = float("nan")

    # Cross-condition Spearman (strictly pairs with group_id[i] != group_id[j])
    emb64 = np.asarray(embeddings, dtype=np.float64)
    z_mat = cdist(emb64, emb64, metric="euclidean")
    o_mat = np.asarray(oracle_w1, dtype=np.float64)
    g = np.asarray(group_ids, dtype=np.int64)
    ii, jj = np.triu_indices(len(g), k=1)
    cross_mask = g[ii] != g[jj]
    cross_spearman = (
        safe_spearman(z_mat[ii[cross_mask], jj[cross_mask]], o_mat[ii[cross_mask], jj[cross_mask]])
        if np.any(cross_mask)
        else float("nan")
    )

    out: Dict[str, Any] = {
        # Pre-registered Primary Metrics
        "within_c_spearman": float(geom["pooled_within_c_spearman"]),
        "within_c_kendall": float(within_kendall),
        "within_c_pairwise_acc": float(within_pw_acc),
        # Secondary Metrics
        "within_c_precision@1": float(geom.get("within_c_precision@1", float("nan"))),
        "within_c_precision@3": float(geom.get("within_c_precision@3", float("nan"))),
        "within_c_precision@5": float(geom.get("within_c_precision@5", float("nan"))),
        "cross_c_spearman": float(cross_spearman),
        "global_spearman": float(geom["global_spearman"]),
        "group_wise_within_c_spearman": float(
            np.nanmean(list(geom.get("per_group_within_c_spearman", {}).values()))
        )
        if geom.get("per_group_within_c_spearman")
        else float("nan"),
    }

    if compute_local_w1 and mc_futures_eval is not None and w1_scales is not None:
        lw = compute_within_condition_local_w1(
            embeddings=embeddings,
            oracle_w1=oracle_w1,
            mc_futures_eval=mc_futures_eval,
            group_ids=group_ids,
            scales=w1_scales,
            k_values=local_w1_ks,
            tie_seed=int(seed) + 1000,
        )
        for k in local_w1_ks:
            out[f"within_c_local_w1@{k}"] = float(lw[f"within_c_local_w1@{k}"])
            out[f"oracle_within_c_local_w1@{k}"] = float(lw[f"oracle_within_c_local_w1@{k}"])
            out[f"within_c_local_w1@{k}_gap"] = float(lw[f"within_c_local_w1@{k}_gap"])

    return out
