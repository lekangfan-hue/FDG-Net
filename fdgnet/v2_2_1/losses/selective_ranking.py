"""Phase C (M5): Selective Within-Condition Ranking Loss with MC confidence filtering & full audit stats.

Exact Section 4.3 formulation:
  L_selective = (1 / sum w_ijk) * sum_{(i,j,k) in T_tau} w_ijk * softplus(-y_ijk * (d_ik^Z - d_ij^Z) * scale)
where:
  C_i == C_j == C_k (strictly within-condition),
  q_ijk = (1/R) sum_{r=1}^R 1[d_ij^{(r)} < d_ik^{(r)}],
  w_ijk = |2 q_ijk - 1|,
  T_tau = { (i,j,k) : max(q_ijk, 1 - q_ijk) >= tau },
  y_ijk = sign(q_ijk - 0.5) in {-1, +1}.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.v2_2_1.sampling.selective_triplet_sampler import select_confident_within_condition_triplets


class SelectiveWithinConditionRankingLoss(nn.Module):
    """M5: Confidence-filtered within-condition softplus ranking loss."""

    def __init__(
        self,
        tau: float = 0.80,
        triplets_per_batch: int = 256,
        logit_scale: float = 4.0,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.triplets_per_batch = int(triplets_per_batch)
        self.logit_scale = float(logit_scale)

    def forward(
        self,
        embeddings: torch.Tensor,
        dist_reps_batch: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> Dict[str, Any]:
        i, j, k, w, y, stats = select_confident_within_condition_triplets(
            group_ids=group_ids,
            dist_reps_batch=dist_reps_batch,
            n_candidates=self.triplets_per_batch,
            tau=self.tau,
        )
        device = embeddings.device
        if i.numel() == 0:
            z0 = embeddings.sum() * 0.0
            return {
                "loss": z0,
                "order_err": z0,
                "n_active": torch.tensor(0, device=device),
                "stats": stats,
            }

        z_dist = torch.cdist(embeddings, embeddings, p=2.0) / (float(embeddings.shape[1]) ** 0.5)
        d_ij = z_dist[i, j]
        d_ik = z_dist[i, k]

        signed_diff = y * (d_ik - d_ij)
        per_trip = F.softplus(-self.logit_scale * signed_diff)
        denom = torch.clamp(w.sum(), min=1e-6)
        loss = (w * per_trip).sum() / denom
        order_err = (signed_diff <= 0.0).to(embeddings.dtype).mean().detach()
        return {
            "loss": loss,
            "order_err": order_err,
            "n_active": torch.tensor(int(i.numel()), device=device),
            "stats": stats,
        }
