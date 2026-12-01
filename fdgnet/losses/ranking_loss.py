"""Oracle W1 margin-ranking triplet loss with vectorized interval-balanced sampling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def safe_pairwise_l2(z: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Compute smooth pairwise Euclidean distance matrix [B, B] with stable gradients."""
    diff = z.unsqueeze(1) - z.unsqueeze(0)
    sq_dist = torch.sum(diff * diff, dim=-1)
    eye = torch.eye(z.size(0), device=z.device, dtype=torch.bool)
    dist = torch.sqrt(torch.where(eye, torch.ones_like(sq_dist), sq_dist + eps))
    return torch.where(eye, torch.zeros_like(dist), dist)


class OracleRankingLoss(nn.Module):
    """Vectorized interval-balanced triplet ranking loss enforcing d_Z(i, j) < d_Z(i, k)."""

    def __init__(
        self,
        margin: float = 0.15,
        min_gap: float = 0.10,
        triplets_per_batch: int = 256,
    ) -> None:
        super().__init__()
        self.margin = float(margin)
        self.min_gap = float(min_gap)
        self.triplets_per_batch = int(triplets_per_batch)

    def forward(
        self,
        embeddings: torch.Tensor,
        oracle_w1_norm: torch.Tensor,
    ) -> torch.Tensor:
        """Compute L_rank = E[max(0, m + d_Z(i, j) - d_Z(i, k))] balanced across distance strata."""
        B = embeddings.size(0)
        device = embeddings.device
        if B < 3:
            return torch.zeros((), device=device, dtype=embeddings.dtype)

        d_z = safe_pairwise_l2(embeddings)
        w1 = oracle_w1_norm.to(device=device, dtype=embeddings.dtype)

        triu_mask = torch.triu(torch.ones((B, B), device=device, dtype=torch.bool), diagonal=1)
        off_vals = w1[triu_mask]
        if off_vals.numel() == 0:
            return torch.zeros((), device=device, dtype=embeddings.dtype)

        q33 = torch.quantile(off_vals, 0.33)
        q67 = torch.quantile(off_vals, 0.67)
        w1_std = torch.std(off_vals)
        min_gap_eff = torch.clamp(0.25 * w1_std, min=1e-4, max=self.min_gap)

        # Sample a rich pool of triplets completely on-device without CPU sync
        n_pool = max(self.triplets_per_batch * 6, 1536)
        anc = torch.randint(0, B, (n_pool,), device=device)
        j = torch.randint(0, B, (n_pool,), device=device)
        k = torch.randint(0, B, (n_pool,), device=device)
        valid = (anc != j) & (anc != k) & (j != k)

        d_ij = w1[anc, j]
        d_ik = w1[anc, k]
        swap = d_ij > d_ik
        pos = torch.where(swap, k, j)
        neg = torch.where(swap, j, k)
        w_pos = torch.where(swap, d_ik, d_ij)
        w_neg = torch.where(swap, d_ij, d_ik)
        gap = w_neg - w_pos

        keep = valid & (gap >= min_gap_eff)
        if not torch.any(keep):
            keep = valid & (gap > 1e-6)
        if not torch.any(keep):
            return torch.zeros((), device=device, dtype=embeddings.dtype)

        anc_k = anc[keep]
        pos_k = pos[keep]
        neg_k = neg[keep]
        wp_k = w_pos[keep]
        wn_k = w_neg[keep]

        losses = F.relu(self.margin + d_z[anc_k, pos_k] - d_z[anc_k, neg_k])

        # Equal-weight stratification across (near vs mid), (near vs far), (mid vs far)
        near_p = wp_k <= q33
        mid_p = (wp_k > q33) & (wp_k <= q67)
        mid_n = (wn_k > q33) & (wn_k <= q67)
        far_n = wn_k > q67

        strata_masks = [near_p & mid_n, near_p & far_n, mid_p & far_n]
        stratum_means = [losses[m].mean() for m in strata_masks if torch.any(m)]
        if stratum_means:
            return torch.stack(stratum_means).mean()
        return losses.mean()
