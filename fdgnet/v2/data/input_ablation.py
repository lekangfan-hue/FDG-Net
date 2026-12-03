"""Six controlled input ablations testing History vs Condition contribution and Shortcut control."""

from __future__ import annotations

from typing import Tuple

import numpy as np


VALID_INPUT_ABLATIONS = (
    "full",
    "drop_condition",
    "drop_history",
    "shuffle_history",
    "shuffle_condition",
    "shuffle_time",
)

INPUT_ABLATION_LABELS = {
    "full": "Full (X, C)",
    "drop_condition": "History-only Input (X, 0)",
    "drop_history": "Condition-only Input (0, C)",
    "shuffle_history": "History-shuffle (Within-Group)",
    "shuffle_condition": "Condition-shuffle (Across-Groups)",
    "shuffle_time": "Time-shuffle (Shared-Var Perm)",
}


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a deterministic permutation with no fixed points when n > 1."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    for _ in range(100):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm.astype(np.int64)
    # Fallback cyclic shift guarantees zero fixed points
    shift = int(rng.integers(1, n))
    return ((np.arange(n) + shift) % n).astype(np.int64)


def apply_input_ablation(
    history_norm: np.ndarray,
    condition_norm: np.ndarray,
    group_ids: np.ndarray,
    ablation: str,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ablated copies of (history_norm, condition_norm) without altering Oracle labels.

    Args:
        history_norm: [N, H, D] standardized history inputs.
        condition_norm: [N, q] standardized condition inputs.
        group_ids: [N] integer Condition Group IDs.
        ablation: One of VALID_INPUT_ABLATIONS.
        seed: Deterministic random seed for shuffle ablations.
    """
    if ablation not in VALID_INPUT_ABLATIONS:
        raise ValueError(f"Unknown ablation '{ablation}'. Valid: {VALID_INPUT_ABLATIONS}")

    h = np.asarray(history_norm, dtype=np.float32).copy()
    c = np.asarray(condition_norm, dtype=np.float32).copy()
    gids = np.asarray(group_ids, dtype=np.int64)
    rng = np.random.default_rng(int(seed))

    if ablation == "full":
        return h, c

    if ablation == "drop_condition":
        return h, np.zeros_like(c, dtype=np.float32)

    if ablation == "drop_history":
        return np.zeros_like(h, dtype=np.float32), c

    if ablation == "shuffle_history":
        # Strictly within each Condition Group: break history <-> Oracle mapping inside group
        out_h = h.copy()
        for g in np.unique(gids):
            idx = np.where(gids == g)[0]
            perm = _derangement(len(idx), rng)
            out_h[idx] = h[idx[perm]]
        return out_h, c

    if ablation == "shuffle_condition":
        # Group-level reassignment of C across Condition Groups; all anchors in a group share new C
        unique_groups = np.unique(gids)
        group_conds = np.stack(
            [c[np.where(gids == g)[0][0]] for g in unique_groups], axis=0
        )  # [G, q]
        perm = _derangement(len(unique_groups), rng)
        out_c = c.copy()
        for pos, g in enumerate(unique_groups):
            idx = np.where(gids == g)[0]
            out_c[idx] = group_conds[perm[pos]][None, :]
        return h, out_c

    if ablation == "shuffle_time":
        # Random time permutation per trajectory, shared across all D variables
        n, H, _ = h.shape
        out_h = np.empty_like(h)
        for i in range(n):
            t_perm = rng.permutation(H)
            out_h[i] = h[i, t_perm, :]
        return out_h, c

    raise AssertionError("Unreachable")
