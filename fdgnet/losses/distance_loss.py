"""Log-space distance regression auxiliary loss matching embedding L2 distance to Oracle W1."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.losses.ranking_loss import safe_pairwise_l2


class OracleDistanceLoss(nn.Module):
    """L_dist = Huber(log(1 + d_Z(i,j)), log(1 + tilde_d*(i,j))) over unique batch pairs."""

    def __init__(self, huber_delta: float = 0.5) -> None:
        super().__init__()
        self.huber_delta = float(huber_delta)

    def forward(
        self,
        embeddings: torch.Tensor,
        oracle_w1_norm: torch.Tensor,
    ) -> torch.Tensor:
        B = embeddings.size(0)
        device = embeddings.device
        if B < 2:
            return torch.zeros((), device=device, dtype=embeddings.dtype)

        d_z = safe_pairwise_l2(embeddings)
        w1 = oracle_w1_norm.to(device=device, dtype=embeddings.dtype).clamp(min=0.0)

        triu_mask = torch.triu(torch.ones((B, B), device=device, dtype=torch.bool), diagonal=1)
        pred_log = torch.log1p(d_z[triu_mask])
        target_log = torch.log1p(w1[triu_mask])
        return F.huber_loss(pred_log, target_log, delta=self.huber_delta, reduction="mean")
