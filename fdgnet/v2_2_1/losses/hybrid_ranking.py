"""Phase C (M4): Hybrid Condition-Aware Ranking Loss L_hybrid = L_within + lambda_c * L_cross."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from fdgnet.v2_2_1.losses.within_condition_ranking import ConditionAwareHardRankingLoss


class HybridRankingLoss(nn.Module):
    """M4: Combines within-condition ranking L_within with weighted cross-condition ranking lambda_c * L_cross."""

    def __init__(
        self,
        lambda_cross: float = 0.25,
        margin: float = 0.15,
        min_gap: float = 0.05,
        triplets_per_batch: int = 256,
    ) -> None:
        super().__init__()
        self.lambda_cross = float(lambda_cross)
        self.within_loss = ConditionAwareHardRankingLoss(
            scope="within", margin=margin, min_gap=min_gap, triplets_per_batch=triplets_per_batch
        )
        self.cross_loss = ConditionAwareHardRankingLoss(
            scope="cross", margin=margin, min_gap=min_gap, triplets_per_batch=triplets_per_batch
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        oracle_dist: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        w_out = self.within_loss(embeddings, oracle_dist, group_ids)
        c_out = self.cross_loss(embeddings, oracle_dist, group_ids)
        total = w_out["loss"] + self.lambda_cross * c_out["loss"]
        return {
            "loss": total,
            "within_loss": w_out["loss"],
            "cross_loss": c_out["loss"],
            "order_err": w_out["order_err"],
            "n_active": w_out["n_active"] + c_out["n_active"],
        }
