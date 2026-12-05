"""Triplet targets, with deterministic treatment of equal distances."""

import numpy as np
import torch


def half_vote(gap):
    """Map negative, zero and positive margins to zero, one half and one."""
    if isinstance(gap, torch.Tensor):
        return (gap.sign() + 1.0) / 2.0
    return (np.sign(gap) + 1.0) / 2.0


def triplet_margins(distances, triplets):
    i, j, k = triplets
    return distances[..., i, k] - distances[..., i, j]


def repeat_probability(margins):
    if margins.ndim != 2 or margins.shape[0] < 1:
        raise ValueError("Expected a nonempty [repeats, triplets] margin matrix")
    if isinstance(margins, torch.Tensor):
        return half_vote(margins).mean(dim=0)
    return half_vote(margins).mean(axis=0)


def within_triplets(groups: np.ndarray) -> np.ndarray:
    """Index all within-group comparisons, once per unordered neighbor pair."""
    rows = []
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        for i in idx:
            candidates = idx[idx != i]
            j, k = np.triu_indices(len(candidates), 1)
            rows.append(np.array([np.full(len(j), i), candidates[j], candidates[k]]))
    return np.concatenate(rows, axis=1) if rows else np.empty((3, 0), dtype=np.intp)
