"""Phase 3: Empirical Monte Carlo ranking confidence q_hat_{ijk} across R independent MC distance repetitions.

Explicitly defined as the empirical ranking confidence under R independent MC draws (NOT a strict Bayesian posterior):
  q_hat_{ijk} = (n_{ijk} + 0.5) / (R + 1),  where n_{ijk} = sum_{r=1}^R 1[d_hat_{ij}^{(r)} < d_hat_{ik}^{(r)}].
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch


def compute_empirical_ranking_confidence_triplets(
    dist_reps: torch.Tensor,
    anchor_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    neg_idx: torch.Tensor,
    smooth: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute empirical ranking confidence q_hat_{ijk} = P_MC(d_{ij} < d_{ik}) for batch triplets.

    Args:
        dist_reps: [R, B, B] tensor of R independent MC distance matrices for the current batch.
        anchor_idx, pos_idx, neg_idx: [K] index tensors in [0, B-1].
        smooth: if True uses Jeffreys smoothing (n + 0.5) / (R + 1), else n / R.
    Returns:
        q_hat: [K] empirical probability that d(i, j) < d(i, k).
        mean_gap: [K] mean signed gap E_MC[d(i, k) - d(i, j)].
    """
    r_count = float(dist_reps.shape[0])
    d_ij = dist_reps[:, anchor_idx, pos_idx]  # [R, K]
    d_ik = dist_reps[:, anchor_idx, neg_idx]  # [R, K]
    wins = (d_ij < d_ik).to(dist_reps.dtype).sum(dim=0)  # [K]
    ties = (d_ij == d_ik).to(dist_reps.dtype).sum(dim=0)
    effective_wins = wins + 0.5 * ties
    if smooth:
        q_hat = (effective_wins + 0.5) / (r_count + 1.0)
    else:
        q_hat = effective_wins / max(r_count, 1.0)
    mean_gap = (d_ik - d_ij).mean(dim=0)
    return q_hat, mean_gap


def confidence_weight_map(q_hat: torch.Tensor, mode: str = "linear") -> torch.Tensor:
    """Map empirical ranking confidence q_hat in (0, 1) to non-negative triplet weight w in [0, 1].

    Supports multiple reasonable weighting schemes (Section 7.5):
      - 'linear':    w = |2*q - 1|
      - 'quadratic': w = (2*q - 1)^2
      - 'entropy':   w = 1 - H_2(q) / log(2)
      - 'threshold': w = 1[|2*q - 1| >= 0.2] * |2*q - 1|
      - 'uniform':   w = 1.0 (unweighted soft ranking)
    """
    if mode == "uniform":
        return torch.ones_like(q_hat)
    margin = torch.abs(2.0 * q_hat - 1.0)
    if mode == "linear":
        return margin
    if mode == "quadratic":
        return margin * margin
    if mode == "entropy":
        q_c = torch.clamp(q_hat, 1e-6, 1.0 - 1e-6)
        h2 = -(q_c * torch.log(q_c) + (1.0 - q_c) * torch.log(1.0 - q_c)) / float(np.log(2.0))
        return torch.clamp(1.0 - h2, 0.0, 1.0)
    if mode == "threshold":
        return torch.where(margin >= 0.20, margin, torch.zeros_like(margin))
    raise ValueError(f"Unknown confidence weighting mode: '{mode}'")


def analyze_ranking_confidence_stability(
    dist_reps_all: np.ndarray,
    ref_dist: np.ndarray,
    r_values: Sequence[int] = (10, 20, 30, 50),
    n_triplets: int = 2000,
    seed: int = 42,
) -> list[Dict[str, Any]]:
    """Audit empirical ranking confidence calibration & stability across R in {10, 20, 30, 50}."""
    R_max, N, _ = dist_reps_all.shape
    rng = np.random.default_rng(int(seed))
    i_idx = rng.integers(0, N, size=n_triplets)
    j_idx = rng.integers(0, N, size=n_triplets)
    k_idx = rng.integers(0, N, size=n_triplets)
    valid = (i_idx != j_idx) & (i_idx != k_idx) & (j_idx != k_idx)
    i_idx, j_idx, k_idx = i_idx[valid], j_idx[valid], k_idx[valid]

    ref_ij = ref_dist[i_idx, j_idx]
    ref_ik = ref_dist[i_idx, k_idx]
    non_tie = np.abs(ref_ik - ref_ij) > 1e-9
    i_idx, j_idx, k_idx = i_idx[non_tie], j_idx[non_tie], k_idx[non_tie]
    true_ord = (ref_dist[i_idx, j_idx] < ref_dist[i_idx, k_idx]).astype(np.float64)

    rows = []
    for r in r_values:
        r_eff = min(int(r), R_max)
        sub = dist_reps_all[:r_eff]
        d_ij = sub[:, i_idx, j_idx]
        d_ik = sub[:, i_idx, k_idx]
        wins = np.sum(d_ij < d_ik, axis=0)
        q_hat = (wins + 0.5) / (r_eff + 1.0)
        w_lin = np.abs(2.0 * q_hat - 1.0)

        # Compare hard ranking accuracy vs high-confidence subset accuracy & Brier calibration
        hard_pred = (d_ij[0] < d_ik[0]).astype(np.float64)
        mean_pred = (q_hat >= 0.5).astype(np.float64)
        hi_conf = w_lin >= 0.6
        lo_conf = w_lin < 0.2
        rows.append(
            {
                "n_mc_reps": int(r_eff),
                "single_draw_hard_order_acc": float(np.mean(hard_pred == true_ord)),
                "ensemble_mean_order_acc": float(np.mean(mean_pred == true_ord)),
                "brier_q_vs_ref": float(np.mean((q_hat - true_ord) ** 2)),
                "mean_confidence_weight": float(np.mean(w_lin)),
                "frac_high_conf_ge_0.6": float(np.mean(hi_conf)),
                "order_acc_high_conf": float(np.mean(mean_pred[hi_conf] == true_ord[hi_conf])) if np.any(hi_conf) else float("nan"),
                "frac_ambiguous_lt_0.2": float(np.mean(lo_conf)),
                "order_acc_ambiguous": float(np.mean(mean_pred[lo_conf] == true_ord[lo_conf])) if np.any(lo_conf) else float("nan"),
            }
        )
    return rows
