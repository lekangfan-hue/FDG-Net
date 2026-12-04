"""Phase C (M1, M2, M3): Global Hard, Within-Condition Hard, and Cross-Condition Hard Ranking + Unified V2.2.1 Objective."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import (
    sample_cross_condition_triplets,
    sample_global_triplets,
    sample_within_condition_triplets,
)


def _hard_hinge_on_triplets(
    embeddings: torch.Tensor,
    oracle_dist: torch.Tensor,
    i: torch.Tensor,
    j: torch.Tensor,
    k: torch.Tensor,
    margin: float = 0.15,
    min_gap: float = 0.05,
) -> Dict[str, torch.Tensor]:
    """Compute margin-hinge ranking loss on oriented triplets where d_oracle(i,j) < d_oracle(i,k) - min_gap."""
    device = embeddings.device
    if i.numel() == 0:
        z0 = embeddings.sum() * 0.0
        return {"loss": z0, "n_active": torch.tensor(0, device=device), "order_err": z0}

    z_dist = torch.cdist(embeddings, embeddings, p=2.0) / (float(embeddings.shape[1]) ** 0.5)
    o_ij = oracle_dist[i, j]
    o_ik = oracle_dist[i, k]

    # Orient so pos_idx is strictly closer than neg_idx in Oracle distance
    swap = o_ij > o_ik
    pos = torch.where(swap, k, j)
    neg = torch.where(swap, j, k)
    o_pos = torch.where(swap, o_ik, o_ij)
    o_neg = torch.where(swap, o_ij, o_ik)
    gap = o_neg - o_pos

    active = gap > float(min_gap)
    if not torch.any(active):
        z0 = embeddings.sum() * 0.0
        return {"loss": z0, "n_active": torch.tensor(0, device=device), "order_err": z0}

    ia, pa, na = i[active], pos[active], neg[active]
    d_pos = z_dist[ia, pa]
    d_neg = z_dist[ia, na]
    losses = F.relu(float(margin) + d_pos - d_neg)
    err = (d_pos >= d_neg).to(embeddings.dtype).mean().detach()
    return {
        "loss": losses.mean(),
        "n_active": torch.tensor(int(ia.numel()), device=device),
        "order_err": err,
    }


class ConditionAwareHardRankingLoss(nn.Module):
    """Implements M1 (global), M2 (within_condition), and M3 (cross_condition) Hard Margin-Hinge Ranking."""

    def __init__(
        self,
        scope: str = "within",  # "global" (M1) | "within" (M2) | "cross" (M3)
        margin: float = 0.15,
        min_gap: float = 0.05,
        triplets_per_batch: int = 256,
    ) -> None:
        super().__init__()
        if scope not in ("global", "within", "cross"):
            raise ValueError(f"Unknown scope '{scope}'")
        self.scope = str(scope)
        self.margin = float(margin)
        self.min_gap = float(min_gap)
        self.triplets_per_batch = int(triplets_per_batch)

    def forward(
        self,
        embeddings: torch.Tensor,
        oracle_dist: torch.Tensor,
        group_ids: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.scope == "global":
            i, j, k = sample_global_triplets(embeddings.shape[0], self.triplets_per_batch, embeddings.device)
        elif self.scope == "within":
            i, j, k = sample_within_condition_triplets(group_ids, self.triplets_per_batch)
        else:
            i, j, k = sample_cross_condition_triplets(group_ids, self.triplets_per_batch)
        return _hard_hinge_on_triplets(
            embeddings, oracle_dist, i, j, k, margin=self.margin, min_gap=self.min_gap
        )


class V221FDARObjective(nn.Module):
    """Unified V2.2.1 FDAR training objective combining identical Token loss + M1..M5 ranking strategy."""

    def __init__(
        self,
        method: str,  # M1_global_hard | M2_within_hard | M3_cross_hard | M4_hybrid | M5_selective_within
        lambda_token: float = 1.0,
        lambda_rank: float = 1.0,
        lambda_cross: float = 0.25,
        selective_tau: float = 0.80,
        margin: float = 0.15,
        min_gap: float = 0.05,
        triplets_per_batch: int = 256,
        softplus_scale: float = 1.0,
        normalize_scales: bool = True,
    ) -> None:
        super().__init__()
        self.method = str(method)
        self.lambda_token = float(lambda_token)
        self.lambda_rank = float(lambda_rank)
        self.normalize_scales = bool(normalize_scales)

        # Reuse exact V1/V2.2 token descriptor loss cleanly
        self.token_loss_mod = FDARLoss(lambda_token=1.0, lambda_rank=0.0, lambda_dist=0.0)

        from fdgnet.v2_2_1.losses.hybrid_ranking import HybridRankingLoss
        from fdgnet.v2_2_1.losses.selective_ranking import SelectiveWithinConditionRankingLoss

        if method == "M1_global_hard":
            self.rank_mod: nn.Module = ConditionAwareHardRankingLoss("global", margin, min_gap, triplets_per_batch)
        elif method == "M2_within_hard":
            self.rank_mod = ConditionAwareHardRankingLoss("within", margin, min_gap, triplets_per_batch)
        elif method == "M3_cross_hard":
            self.rank_mod = ConditionAwareHardRankingLoss("cross", margin, min_gap, triplets_per_batch)
        elif method == "M4_hybrid":
            self.rank_mod = HybridRankingLoss(lambda_cross, margin, min_gap, triplets_per_batch)
        elif method == "M5_selective_within":
            self.rank_mod = SelectiveWithinConditionRankingLoss(
                tau=selective_tau, triplets_per_batch=triplets_per_batch, logit_scale=softplus_scale
            )
        else:
            raise ValueError(f"Unknown V2.2.1 method '{method}'")

        self.register_buffer("scale_tok", torch.tensor(1.0))
        self.register_buffer("scale_rk", torch.tensor(1.0))
        self._calibrated = False

    def forward(
        self,
        model_out: Dict[str, Any],
        target_descriptors: Dict[str, torch.Tensor],
        oracle_dist_norm: torch.Tensor,
        group_ids: torch.Tensor,
        dist_reps_batch: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        tok_out = self.token_loss_mod(model_out, target_descriptors, oracle_dist_norm)
        l_tok = tok_out["token_loss"]

        if self.method == "M5_selective_within":
            if dist_reps_batch is None:
                raise ValueError("M5_selective_within requires dist_reps_batch [R, B, B]")
            rk_out = self.rank_mod(model_out["embedding"], dist_reps_batch, group_ids)
        else:
            rk_out = self.rank_mod(model_out["embedding"], oracle_dist_norm, group_ids)

        l_rk = rk_out["loss"]

        if self.normalize_scales:
            if not self._calibrated and torch.is_grad_enabled() and float(l_rk.detach().item()) > 1e-6:
                self.scale_tok.fill_(max(float(l_tok.detach().item()), 1e-3))
                self.scale_rk.fill_(max(float(l_rk.detach().item()), 1e-3))
                self._calibrated = True
            total = self.lambda_token * (l_tok / self.scale_tok) + self.lambda_rank * (l_rk / self.scale_rk)
        else:
            total = self.lambda_token * l_tok + self.lambda_rank * l_rk

        out: Dict[str, Any] = {
            "total_loss": total,
            "token_loss": l_tok,
            "ranking_loss": l_rk,
            "order_err": rk_out.get("order_err", torch.tensor(0.0, device=l_tok.device)),
        }
        if "stats" in rk_out:
            out["selective_stats"] = rk_out["stats"]
        return out
