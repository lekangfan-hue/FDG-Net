"""Joint FDAR Loss combining Distribution Descriptor, Oracle Ranking, and Distance Regression."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from fdgnet.losses.distance_loss import OracleDistanceLoss
from fdgnet.losses.ranking_loss import OracleRankingLoss
from fdgnet.losses.token_loss import TokenDescriptorLoss


class FDARLoss(nn.Module):
    """L_FDAR = lambda_token * L_token + lambda_rank * L_rank + lambda_dist * L_dist."""

    def __init__(
        self,
        lambda_token: float = 1.0,
        lambda_rank: float = 1.0,
        lambda_dist: float = 0.2,
        token_weights: Optional[Dict[str, float]] = None,
        ranking_margin: float = 0.15,
        ranking_min_gap: float = 0.10,
        ranking_triplets_per_batch: int = 256,
        huber_delta: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_token = float(lambda_token)
        self.lambda_rank = float(lambda_rank)
        self.lambda_dist = float(lambda_dist)

        self.token_loss_fn = TokenDescriptorLoss(
            token_weights=token_weights, huber_delta=huber_delta
        )
        self.ranking_loss_fn = OracleRankingLoss(
            margin=ranking_margin,
            min_gap=ranking_min_gap,
            triplets_per_batch=ranking_triplets_per_batch,
        )
        self.distance_loss_fn = OracleDistanceLoss(huber_delta=min(huber_delta, 0.5))

    def forward(
        self,
        model_out: Dict[str, Any],
        target_descriptors: Dict[str, torch.Tensor],
        oracle_w1_norm: torch.Tensor,
    ) -> Dict[str, Any]:
        embeddings = model_out["embedding"]
        pred_descriptors = model_out["descriptors"]

        l_token, per_token = self.token_loss_fn(pred_descriptors, target_descriptors)
        l_rank = self.ranking_loss_fn(embeddings, oracle_w1_norm)
        l_dist = self.distance_loss_fn(embeddings, oracle_w1_norm)

        total = (
            self.lambda_token * l_token
            + self.lambda_rank * l_rank
            + self.lambda_dist * l_dist
        )
        return {
            "total_loss": total,
            "token_loss": l_token,
            "ranking_loss": l_rank,
            "distance_loss": l_dist,
            "per_token_loss": per_token,
        }
