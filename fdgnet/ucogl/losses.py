"""UCOGL Core Loss & All 7 Orthogonal Baselines under Identical DGCE Backbone and Total MC Budget B = R * M.

8-Method Orthogonal Comparison Matrix (Section 5):
  1. M1_global_hard         : Global hard Hinge ranking on Pooled distance d_pool (no reliability)
  2. M2_within_hard         : Within-condition hard Hinge ranking on Pooled distance d_pool (no reliability)
  3. A1_hard_bce            : Within-condition hard BCE on Pooled distance d_pool (isolates Hinge -> BCE)
  4. A2_soft_bce            : Within-condition soft BCE with p_hat, unweighted w=1 (isolates hard -> soft label)
  5. A3_weighted_hard       : Within-condition hard label 1[p_hat > 0.5] + Hoeffding weight w=(2 q^L - 1)^gamma
  6. A4_weighted_soft_emp   : Within-condition soft label p_hat + empirical weight w=(2 q_hat - 1)^gamma (no Hoeffding)
  7. A5_selective_thresh    : Within-condition soft label p_hat + hard threshold filter 1[q_hat >= tau_sel]
  8. UCOGL                  : Within-condition soft label p_hat + Hoeffding conservative weight w=(2 q^L - 1)^gamma
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.ucogl.mc_supervision import estimate_triplet_reliability
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import (
    sample_global_triplets,
    sample_within_condition_triplets,
)


UCOGL_METHODS = (
    "M1_global_hard",
    "M2_within_hard",
    "A1_hard_bce",
    "A2_soft_bce",
    "A3_weighted_hard",
    "A4_weighted_soft_emp",
    "A5_selective_thresh",
    "UCOGL",
)


def _embedding_distances(embeddings: torch.Tensor) -> torch.Tensor:
    return torch.cdist(embeddings, embeddings, p=2.0) / (float(embeddings.shape[1]) ** 0.5)


def _binary_cross_entropy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Numerically stable soft-label BCE: -[p log sigma(z) + (1-p) log(1-sigma(z))]."""
    return F.binary_cross_entropy_with_logits(logits, targets, reduction="none")


class UCOGLObjective(nn.Module):
    """Unified objective supporting UCOGL and all 7 orthogonal baselines with identical Token loss."""

    def __init__(
        self,
        method: str,
        tau_temp: float = 0.15,        # temperature tau in p_theta = sigma((d_ik - d_ij) / tau)
        gamma: float = 1.0,            # reliability exponent in w = (2 q^L - 1)^gamma
        delta: float = 0.10,           # Hoeffding confidence level delta
        selective_tau: float = 0.80,   # threshold tau_sel for A5_selective_thresh only
        hinge_margin: float = 0.15,    # margin for M1/M2 Hinge baselines only
        hinge_min_gap: float = 0.0,    # 0.0 by default for clean fair comparison without hidden gap drops
        triplets_per_batch: int = 256,
        lambda_token: float = 1.0,
        lambda_rank: float = 1.0,
        normalize_scales: bool = True,
        normalize_rank_weights: bool = True,
    ) -> None:
        super().__init__()
        if method not in (*UCOGL_METHODS, "A1_repeat_hard_bce"):
            raise ValueError(f"Unknown method '{method}'. Expected one of {UCOGL_METHODS}")
        if float(tau_temp) <= 0.0:
            raise ValueError(f"tau_temp must be > 0, got {tau_temp}")
        self.method = str(method)
        self.tau_temp = float(tau_temp)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.selective_tau = float(selective_tau)
        self.hinge_margin = float(hinge_margin)
        self.hinge_min_gap = float(hinge_min_gap)
        self.triplets_per_batch = int(triplets_per_batch)
        self.lambda_token = float(lambda_token)
        self.lambda_rank = float(lambda_rank)
        self.normalize_scales = bool(normalize_scales)
        self.normalize_rank_weights = bool(normalize_rank_weights)

        # Identical V1/V2.2 token descriptor loss across all 8 methods
        self.token_loss_mod = FDARLoss(lambda_token=1.0, lambda_rank=0.0, lambda_dist=0.0)
        self.register_buffer("scale_tok", torch.tensor(1.0))
        self.register_buffer("scale_rk", torch.tensor(1.0))
        self._calibrated = False

    def forward(
        self,
        model_out: Dict[str, Any],
        target_descriptors: Dict[str, torch.Tensor],
        dist_point_norm: torch.Tensor,          # [B, B] Pooled (or Ensemble ablation) normalized distance
        group_ids: torch.Tensor,                # [B] discrete condition group ID (used ONLY for triplet scoping)
        dist_reps_batch: Optional[torch.Tensor] = None,  # [R, B, B] independent MC replicates
    ) -> Dict[str, Any]:
        tok_out = self.token_loss_mod(model_out, target_descriptors, dist_point_norm)
        l_tok = tok_out["token_loss"]

        emb = model_out["embedding"]
        device = emb.device
        z_dist = _embedding_distances(emb)

        if self.method == "M1_global_hard":
            i, j, k = sample_global_triplets(emb.shape[0], self.triplets_per_batch, device)
        else:
            i, j, k = sample_within_condition_triplets(group_ids, self.triplets_per_batch)

        if i.numel() == 0:
            z0 = emb.sum() * 0.0
            return {
                "total_loss": self.lambda_token * l_tok,
                "token_loss": l_tok,
                "ranking_loss": z0,
                "order_err": z0,
                "active_fraction": 0.0,
                "mean_weight": 0.0,
                "triplet_logs": None,
            }

        # Embedding logit: (d_ik^Z - d_ij^Z) / tau
        z_diff = z_dist[i, k] - z_dist[i, j]
        logits = z_diff / self.tau_temp

        triplet_logs: Optional[Dict[str, torch.Tensor]] = None

        if self.method in ("M1_global_hard", "M2_within_hard"):
            d_ij = dist_point_norm[i, j]
            d_ik = dist_point_norm[i, k]
            swap = d_ij > d_ik
            pos = torch.where(swap, k, j)
            neg = torch.where(swap, j, k)
            gap = torch.abs(d_ik - d_ij)
            active = gap > self.hinge_min_gap
            if not torch.any(active):
                l_rk = emb.sum() * 0.0
                order_err = l_rk
                active_frac = 0.0
                mean_w = 0.0
            else:
                ia, pa, na = i[active], pos[active], neg[active]
                d_pos = z_dist[ia, pa]
                d_neg = z_dist[ia, na]
                l_rk = F.relu(self.hinge_margin + d_pos - d_neg).mean()
                order_err = (d_pos >= d_neg).to(emb.dtype).mean().detach()
                active_frac = float(active.to(torch.float32).mean().item())
                mean_w = 1.0

        elif self.method == "A1_hard_bce":
            # Exact hard-label BCE using Pooled (or Ensemble) distance: target y = 1 if d_ik > d_ij else 0
            g_pt = dist_point_norm[i, k] - dist_point_norm[i, j]
            non_tie = torch.abs(g_pt) > 1e-12
            if not torch.any(non_tie):
                l_rk = emb.sum() * 0.0
                order_err = l_rk
                active_frac, mean_w = 0.0, 0.0
            else:
                y_hard = (g_pt[non_tie] > 0.0).to(emb.dtype)
                l_rk = _binary_cross_entropy_from_logits(logits[non_tie], y_hard).mean()
                pred_pos = z_diff[non_tie] > 0.0
                order_err = (pred_pos != (y_hard > 0.5)).to(emb.dtype).mean().detach()
                active_frac = float(non_tie.to(torch.float32).mean().item())
                mean_w = 1.0

        else:
            # All methods using R >= 2 independent MC replicates: A2, A3, A4, A5, UCOGL
            if dist_reps_batch is None:
                raise ValueError(f"Method '{self.method}' requires dist_reps_batch [R, B, B] with R >= 2")
            rel = estimate_triplet_reliability(
                dist_reps_batch, i, j, k, delta=self.delta, gamma=self.gamma
            )
            p_hat = rel["p_hat"].to(emb.dtype)
            q_hat = rel["q_hat"].to(emb.dtype)
            q_lower = rel["q_lower"].to(emb.dtype)
            w_ucogl = rel["w_ucogl"].to(emb.dtype)
            w_emp = rel["w_emp"].to(emb.dtype)
            y_hard = (p_hat > 0.5).to(emb.dtype)

            if self.method == "A1_repeat_hard_bce":
                targets = torch.where(p_hat == 0.5, p_hat, y_hard)
                weights = torch.ones_like(p_hat)
            elif self.method == "A2_soft_bce":
                targets = p_hat
                weights = torch.ones_like(p_hat)
            elif self.method == "A3_weighted_hard":
                targets = y_hard
                weights = w_ucogl
            elif self.method == "A4_weighted_soft_emp":
                targets = p_hat
                weights = w_emp
            elif self.method == "A5_selective_thresh":
                targets = p_hat
                weights = (q_hat >= self.selective_tau).to(emb.dtype)
            elif self.method == "UCOGL":
                targets = p_hat
                weights = w_ucogl
            else:
                raise RuntimeError(f"Unhandled method '{self.method}'")

            w_sum = weights.sum()
            if float(w_sum.detach().item()) <= 1e-8:
                l_rk = emb.sum() * 0.0
                order_err = emb.sum() * 0.0
                active_frac = 0.0
                mean_w = 0.0
            else:
                per_bce = _binary_cross_entropy_from_logits(logits, targets)
                denominator = w_sum if self.normalize_rank_weights else weights.numel()
                l_rk = (weights * per_bce).sum() / denominator
                active_mask = weights > 1e-8
                decisive = active_mask & (torch.abs(p_hat - 0.5) > 1e-6)
                if torch.any(decisive):
                    order_err = ((z_diff[decisive] > 0.0) != (p_hat[decisive] > 0.5)).to(emb.dtype).mean().detach()
                else:
                    order_err = emb.sum() * 0.0
                active_frac = float(active_mask.to(torch.float32).mean().item())
                mean_w = float(weights.mean().detach().item())

            triplet_logs = {
                "i": i.detach(),
                "j": j.detach(),
                "k": k.detach(),
                "p_hat": p_hat.detach(),
                "q_hat": q_hat.detach(),
                "q_lower": q_lower.detach(),
                "weight": weights.detach(),
            }

        if self.normalize_scales:
            if not self._calibrated and torch.is_grad_enabled() and float(l_rk.detach().item()) > 1e-6:
                self.scale_tok.fill_(max(float(l_tok.detach().item()), 1e-3))
                self.scale_rk.fill_(max(float(l_rk.detach().item()), 1e-3))
                self._calibrated = True
            total = self.lambda_token * (l_tok / self.scale_tok) + self.lambda_rank * (l_rk / self.scale_rk)
        else:
            total = self.lambda_token * l_tok + self.lambda_rank * l_rk

        return {
            "total_loss": total,
            "token_loss": l_tok,
            "ranking_loss": l_rk,
            "order_err": order_err,
            "active_fraction": active_frac,
            "mean_weight": mean_w,
            "triplet_logs": triplet_logs,
        }
