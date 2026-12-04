"""Phase C (M5): Selective Within-Condition Triplet Sampler with MC confidence filtering & full audit telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch

from fdgnet.v2_2_1.sampling.condition_triplet_sampler import sample_within_condition_triplets


@dataclass
class SelectiveTripletStats:
    """Audit telemetry required by Section 4.3 (M5): prevents hiding hard-sample dropping."""

    n_candidate: int
    n_kept: int
    n_dropped: int
    kept_fraction: float
    dropped_fraction: float
    mean_confidence: float
    mean_weight_kept: float
    per_condition_kept: Dict[int, int]


def select_confident_within_condition_triplets(
    group_ids: torch.Tensor,
    dist_reps_batch: torch.Tensor,
    n_candidates: int,
    tau: float = 0.80,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, SelectiveTripletStats]:
    """Sample within-condition (C_i=C_j=C_k) triplets and retain ONLY those with max(q_ijk, 1-q_ijk) >= tau.

    Computes exact Section 4.3 quantities:
      q_ijk = (1/R) sum_{r=1}^R 1[d_ij^{(r)} < d_ik^{(r)}]  (with 0.5 weight on exact ties)
      w_ijk = |2 * q_ijk - 1|
      y_ijk = sign(q_ijk - 0.5) in {-1, +1}
    """
    if not (0.5 < float(tau) <= 1.0):
        raise ValueError(f"Confidence threshold tau must lie in (0.5, 1.0], got {tau}")

    i_c, j_c, k_c = sample_within_condition_triplets(group_ids, n_triplets=int(n_candidates))
    n_cand = int(i_c.numel())
    device = group_ids.device

    if n_cand == 0:
        e_l = torch.empty(0, dtype=torch.long, device=device)
        e_f = torch.empty(0, dtype=dist_reps_batch.dtype, device=device)
        stats = SelectiveTripletStats(0, 0, 0, 0.0, 1.0, 0.5, 0.0, {})
        return e_l, e_l, e_l, e_f, e_f, stats

    r_count = float(dist_reps_batch.shape[0])
    d_ij = dist_reps_batch[:, i_c, j_c]  # [R, N_cand]
    d_ik = dist_reps_batch[:, i_c, k_c]  # [R, N_cand]

    wins = (d_ij < d_ik).to(dist_reps_batch.dtype).sum(dim=0)
    ties = (d_ij == d_ik).to(dist_reps_batch.dtype).sum(dim=0)
    q = (wins + 0.5 * ties) / max(r_count, 1.0)  # exact unsmoothed frequency per Section 4.3
    conf = torch.maximum(q, 1.0 - q)
    w = torch.abs(2.0 * q - 1.0)
    y = torch.where(q >= 0.5, torch.ones_like(q), -torch.ones_like(q))

    keep_mask = conf >= (float(tau) - 1e-8)
    i_k = i_c[keep_mask]
    j_k = j_c[keep_mask]
    k_k = k_c[keep_mask]
    w_k = w[keep_mask]
    y_k = y[keep_mask]

    n_kept = int(i_k.numel())
    n_drop = n_cand - n_kept
    per_cond: Dict[int, int] = {}
    if n_kept > 0:
        kept_g = group_ids[i_k].detach().cpu().tolist()
        for g in kept_g:
            per_cond[int(g)] = per_cond.get(int(g), 0) + 1

    stats = SelectiveTripletStats(
        n_candidate=n_cand,
        n_kept=n_kept,
        n_dropped=n_drop,
        kept_fraction=float(n_kept / max(n_cand, 1)),
        dropped_fraction=float(n_drop / max(n_cand, 1)),
        mean_confidence=float(conf.mean().item()),
        mean_weight_kept=float(w_k.mean().item()) if n_kept > 0 else 0.0,
        per_condition_kept=per_cond,
    )
    return i_k, j_k, k_k, w_k.detach(), y_k.detach(), stats
