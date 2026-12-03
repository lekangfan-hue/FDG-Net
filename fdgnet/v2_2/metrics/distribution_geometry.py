"""Unified V2.2 distribution geometry evaluation helpers (Spearman, Kendall, Precision@K, Local W1)."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np
from scipy.spatial.distance import cdist

from fdgnet.v2_1.metrics.conditional_geometry import compute_unified_within_c_geometry
from fdgnet.v2_2.metrics.distance_uncertainty import safe_kendall


def compute_v22_geometry_summary(
    embeddings: np.ndarray,
    oracle_w1: np.ndarray,
    group_ids: np.ndarray,
    precision_ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, Any]:
    """Extend V2.1 unified within-condition geometry with pooled Within-C Kendall tau."""
    geom = compute_unified_within_c_geometry(
        embeddings=embeddings,
        oracle_w1=oracle_w1,
        group_ids=group_ids,
        precision_ks=precision_ks,
    )
    tables = geom["group_pair_tables"]
    if tables:
        z_all = np.concatenate([t[0] for t in tables.values()])
        o_all = np.concatenate([t[1] for t in tables.values()])
        geom["pooled_within_c_kendall"] = safe_kendall(z_all, o_all)
    else:
        geom["pooled_within_c_kendall"] = float("nan")
    return geom
