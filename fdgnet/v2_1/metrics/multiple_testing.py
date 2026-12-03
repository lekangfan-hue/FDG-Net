"""Multiple testing corrections (Holm-Bonferroni & Benjamini-Hochberg) and honest p-value formatting."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np


def holm_correction(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values (preserves NaN positions)."""
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    valid_idx = np.where(np.isfinite(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return out.tolist()

    order = valid_idx[np.argsort(arr[valid_idx])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(arr[idx]) * float(m - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out.tolist()


def benjamini_hochberg_correction(p_values: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR q-values (preserves NaN positions)."""
    arr = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(arr, np.nan)
    valid_idx = np.where(np.isfinite(arr))[0]
    m = len(valid_idx)
    if m == 0:
        return out.tolist()

    order = valid_idx[np.argsort(arr[valid_idx])]
    q_vals = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rev_rank in range(m - 1, -1, -1):
        idx = order[rev_rank]
        adj = min(1.0, float(arr[idx]) * float(m) / float(rev_rank + 1))
        running_min = min(running_min, adj)
        q_vals[rev_rank] = running_min
    for rank, idx in enumerate(order):
        out[idx] = q_vals[rank]
    return out.tolist()


def format_p_value(p: float) -> str:
    """Strictly forbid 'p=0.000': output 'p < 0.001' or exact formatted value."""
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.4f}"
