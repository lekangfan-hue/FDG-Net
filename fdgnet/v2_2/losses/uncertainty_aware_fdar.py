"""Phase 3: Unified V2.2 Uncertainty-Aware FDAR Loss supporting all 5 canonical comparison methods (M1-M5).

Methods (Section 7.2 & 7.6):
  - M1_v21_hard_full:    V2.1 historical baseline (Token + Hard Ranking + 0.2 Distance)
  - M2_token_hard_rank:  Primary V2.2 baseline (Token + Hard Ranking, lambda_dist=0)
  - M3_token_soft_rank:  Token + Unweighted Soft Ranking (w=1)
  - M4_token_wsoft_rank: Token + Confidence-Weighted Soft Ranking (w=|2q-1| or quadratic/entropy/threshold)
  - M5_token_soft_dist:  Token + Soft Ranking + Small validation-selected Distance weight
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from fdgnet.v2_1.losses.loss_ablation import ScaleNormalizedFDARLoss
from fdgnet.v2_2.losses.soft_ranking import SoftRankingLoss


V22_METHOD_SPECS: Dict[str, Dict[str, Any]] = {
    "M1_v21_hard_full": {
        "ranking_mode": "hard",
        "lambda_token": 1.0,
        "lambda_rank": 1.0,
        "lambda_dist": 0.2,
        "weight_mode": "uniform",
    },
    "M2_token_hard_rank": {
        "ranking_mode": "hard",
        "lambda_token": 1.0,
        "lambda_rank": 1.0,
        "lambda_dist": 0.0,
        "weight_mode": "uniform",
    },
    "M3_token_soft_rank": {
        "ranking_mode": "soft",
        "lambda_token": 1.0,
        "lambda_rank": 1.0,
        "lambda_dist": 0.0,
        "weight_mode": "uniform",
    },
    "M4_token_wsoft_rank": {
        "ranking_mode": "soft",
        "lambda_token": 1.0,
        "lambda_rank": 1.0,
        "lambda_dist": 0.0,
        "weight_mode": "linear",
    },
    "M5_token_soft_dist": {
        "ranking_mode": "soft",
        "lambda_token": 1.0,
        "lambda_rank": 1.0,
        "lambda_dist": 0.01,  # Selected strictly via Validation sweep in Phase 3
        "weight_mode": "linear",
    },
}


class UncertaintyAwareFDARLoss(nn.Module):
    """Combines DGCE Token descriptor supervision with Hard or Uncertainty-Aware Soft Ranking (+ optional Dist)."""

    def __init__(
        self,
        ranking_mode: str = "soft",  # "hard" | "soft"
        lambda_token: float = 1.0,
        lambda_rank: float = 1.0,
        lambda_dist: float = 0.0,
        weight_mode: str = "linear",
        soft_temperature: float = 0.25,
        ranking_margin: float = 0.15,
        ranking_min_gap: float = 0.10,
        triplets_per_batch: int = 256,
        huber_delta: float = 1.0,
        normalize_scales: bool = True,
        smooth_q: bool = True,
    ) -> None:
        super().__init__()
        if ranking_mode not in ("hard", "soft"):
            raise ValueError(f"ranking_mode must be 'hard' or 'soft', got '{ranking_mode}'")
        self.ranking_mode = str(ranking_mode)
        self.lambda_token = float(lambda_token)
        self.lambda_rank = float(lambda_rank)
        self.lambda_dist = float(lambda_dist)
        self.normalize_scales = bool(normalize_scales)

        # Reuse exact V2.1 ScaleNormalizedFDARLoss for token, hard ranking, and distance components
        self.base_fdar = ScaleNormalizedFDARLoss(
            lambda_token=lambda_token,
            lambda_rank=lambda_rank if ranking_mode == "hard" else 0.0,
            lambda_dist=lambda_dist,
            ranking_margin=ranking_margin,
            ranking_min_gap=ranking_min_gap,
            ranking_triplets_per_batch=triplets_per_batch,
            huber_delta=huber_delta,
            normalize_scales=False,
        )
        self.soft_rank = SoftRankingLoss(
            temperature=soft_temperature,
            weight_mode=weight_mode,
            triplets_per_batch=triplets_per_batch,
            smooth_q=smooth_q,
        )

        self.register_buffer("scale_token", torch.tensor(1.0))
        self.register_buffer("scale_rank", torch.tensor(1.0))
        self.register_buffer("scale_dist", torch.tensor(1.0))
        self._calibrated = False

    def forward(
        self,
        model_out: Dict[str, Any],
        target_descriptors: Dict[str, torch.Tensor],
        oracle_dist_norm: torch.Tensor,
        dist_reps_batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        raw = self.base_fdar(model_out, target_descriptors, oracle_dist_norm)
        l_tok = raw["token_loss"]
        l_dist = raw["distance_loss"]

        if self.ranking_mode == "hard":
            l_rk = raw["ranking_loss"]
            mean_w = torch.tensor(1.0, device=l_tok.device)
        else:
            if dist_reps_batch is None:
                raise ValueError("dist_reps_batch [R, B, B] is required when ranking_mode == 'soft'")
            sr = self.soft_rank(model_out["embedding"], dist_reps_batch)
            l_rk = sr["loss"]
            mean_w = sr["mean_weight"]

        if self.normalize_scales:
            if not self._calibrated and torch.is_grad_enabled():
                self.scale_token.fill_(max(float(l_tok.detach().item()), 1e-3))
                self.scale_rank.fill_(max(float(l_rk.detach().item()), 1e-3))
                self.scale_dist.fill_(max(float(l_dist.detach().item()), 1e-3))
                self._calibrated = True
            total = (
                self.lambda_token * (l_tok / self.scale_token)
                + self.lambda_rank * (l_rk / self.scale_rank)
                + self.lambda_dist * (l_dist / self.scale_dist)
            )
        else:
            total = self.lambda_token * l_tok + self.lambda_rank * l_rk + self.lambda_dist * l_dist

        return {
            "total_loss": total,
            "token_loss": l_tok,
            "ranking_loss": l_rk,
            "distance_loss": l_dist,
            "mean_conf_weight": mean_w,
        }
