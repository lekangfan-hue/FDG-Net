"""Phase 3: Soft Ranking Loss & Confidence-Weighted Soft Ranking Loss for finite-sample geometry learning."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.v2_2.metrics.ranking_confidence import (
    compute_empirical_ranking_confidence_triplets,
    confidence_weight_map,
)


def sample_batch_triplets(
    batch_size: int,
    n_triplets: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample valid (i, j, k) triplets with pairwise distinct indices within a mini-batch."""
    if batch_size < 3:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty
    # Oversample slightly and filter distinct indices cleanly on GPU
    n_draw = max(int(n_triplets) * 2, 64)
    i = torch.randint(0, batch_size, (n_draw,), device=device)
    j = torch.randint(0, batch_size, (n_draw,), device=device)
    k = torch.randint(0, batch_size, (n_draw,), device=device)
    valid = (i != j) & (i != k) & (j != k)
    i, j, k = i[valid][:n_triplets], j[valid][:n_triplets], k[valid][:n_triplets]
    return i, j, k


class SoftRankingLoss(nn.Module):
    """Uncertainty-aware Soft Ranking and Confidence-Weighted Soft Ranking loss.

    Model preference probability:
      p_theta(i, j, k) = sigmoid((d_Z(i, k) - d_Z(i, j)) / tau)
    Soft cross-entropy:
      L_soft(i, j, k) = -q_hat * log(p_theta) - (1 - q_hat) * log(1 - p_theta)
    Confidence-weighted objective:
      L_weighted = sum w(q_hat) * L_soft / (sum w(q_hat) + eps)
    """

    def __init__(
        self,
        temperature: float = 0.25,
        weight_mode: str = "uniform",  # "uniform" (M3) | "linear" (M4) | "quadratic" | "entropy" | "threshold"
        triplets_per_batch: int = 256,
        smooth_q: bool = True,
        normalize_embedding_dist: bool = True,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = float(temperature)
        self.weight_mode = str(weight_mode)
        self.triplets_per_batch = int(triplets_per_batch)
        self.smooth_q = bool(smooth_q)
        self.normalize_embedding_dist = bool(normalize_embedding_dist)

    def forward(
        self,
        embeddings: torch.Tensor,
        dist_reps_batch: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute soft or confidence-weighted ranking loss on a batch.

        Args:
            embeddings: [B, D_z] learned representations.
            dist_reps_batch: [R, B, B] independent MC distance replicates for the batch.
        """
        bsz = embeddings.shape[0]
        device = embeddings.device
        i, j, k = sample_batch_triplets(bsz, self.triplets_per_batch, device=device)
        if i.numel() == 0:
            zero = embeddings.sum() * 0.0
            return {"loss": zero, "mean_q": zero, "mean_weight": zero, "n_triplets": torch.tensor(0, device=device)}

        # Compute pairwise L2 distances in embedding space (scale-normalized by sqrt(D_z) for stable logits)
        z_dist = torch.cdist(embeddings, embeddings, p=2.0)
        if self.normalize_embedding_dist:
            z_dist = z_dist / (float(embeddings.shape[1]) ** 0.5)

        d_ij = z_dist[i, j]
        d_ik = z_dist[i, k]
        logits = (d_ik - d_ij) / self.temperature

        q_hat, _ = compute_empirical_ranking_confidence_triplets(
            dist_reps_batch, i, j, k, smooth=self.smooth_q
        )
        bce = F.binary_cross_entropy_with_logits(logits, q_hat.detach(), reduction="none")
        weights = confidence_weight_map(q_hat.detach(), mode=self.weight_mode)

        denom = torch.clamp(weights.sum(), min=1e-6)
        loss = (weights * bce).sum() / denom
        return {
            "loss": loss,
            "mean_q": q_hat.mean().detach(),
            "mean_weight": weights.mean().detach(),
            "n_triplets": torch.tensor(int(i.numel()), device=device),
        }
