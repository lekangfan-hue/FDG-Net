"""Phase C: Seven FDAR loss combinations (L1-L7), scale normalization, and lambda sensitivity helpers."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from fdgnet.losses.fdar_loss import FDARLoss


# Seven canonical FDAR loss ablation combinations (Section 7.1)
LOSS_ABLATION_SPECS: Dict[str, Dict[str, float]] = {
    "L1_token_only": {"lambda_token": 1.0, "lambda_rank": 0.0, "lambda_dist": 0.0},
    "L2_rank_only": {"lambda_token": 0.0, "lambda_rank": 1.0, "lambda_dist": 0.0},
    "L3_dist_only": {"lambda_token": 0.0, "lambda_rank": 0.0, "lambda_dist": 1.0},
    "L4_token_rank": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.0},
    "L5_token_dist": {"lambda_token": 1.0, "lambda_rank": 0.0, "lambda_dist": 1.0},
    "L6_rank_dist": {"lambda_token": 0.0, "lambda_rank": 1.0, "lambda_dist": 1.0},
    "L7_full_fdar": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2},
}


class ScaleNormalizedFDARLoss(nn.Module):
    """Wraps V1/V2 FDARLoss with optional initial-scale normalization so component weights are comparable."""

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
        normalize_scales: bool = False,
    ) -> None:
        super().__init__()
        self.base = FDARLoss(
            lambda_token=lambda_token,
            lambda_rank=lambda_rank,
            lambda_dist=lambda_dist,
            token_weights=token_weights,
            ranking_margin=ranking_margin,
            ranking_min_gap=ranking_min_gap,
            ranking_triplets_per_batch=ranking_triplets_per_batch,
            huber_delta=huber_delta,
        )
        self.normalize_scales = bool(normalize_scales)
        self.register_buffer("scale_token", torch.tensor(1.0))
        self.register_buffer("scale_rank", torch.tensor(1.0))
        self.register_buffer("scale_dist", torch.tensor(1.0))
        self._calibrated = False

    def calibrate_scales(self, l_token: float, l_rank: float, l_dist: float) -> None:
        self.scale_token.fill_(max(float(l_token), 1e-3))
        self.scale_rank.fill_(max(float(l_rank), 1e-3))
        self.scale_dist.fill_(max(float(l_dist), 1e-3))
        self._calibrated = True

    def forward(
        self,
        model_out: Dict[str, Any],
        target_descriptors: Dict[str, torch.Tensor],
        oracle_w1_norm: torch.Tensor,
    ) -> Dict[str, Any]:
        raw = self.base(model_out, target_descriptors, oracle_w1_norm)
        if not self.normalize_scales:
            return raw

        if not self._calibrated and torch.is_grad_enabled():
            self.calibrate_scales(
                float(raw["token_loss"].detach().item()),
                float(raw["ranking_loss"].detach().item()),
                float(raw["distance_loss"].detach().item()),
            )

        lt = raw["token_loss"] / self.scale_token
        lr = raw["ranking_loss"] / self.scale_rank
        ld = raw["distance_loss"] / self.scale_dist
        total = (
            self.base.lambda_token * lt
            + self.base.lambda_rank * lr
            + self.base.lambda_dist * ld
        )
        return {
            "total_loss": total,
            "token_loss": raw["token_loss"],
            "ranking_loss": raw["ranking_loss"],
            "distance_loss": raw["distance_loss"],
            "norm_token_loss": lt,
            "norm_ranking_loss": lr,
            "norm_distance_loss": ld,
            "per_token_loss": raw["per_token_loss"],
        }
