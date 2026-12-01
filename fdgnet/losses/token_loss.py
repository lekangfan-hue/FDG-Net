"""Distribution descriptor Huber loss across active Distribution Tokens."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenDescriptorLoss(nn.Module):
    """Weighted sum of Huber losses across active Distribution Token descriptor heads."""

    def __init__(
        self,
        token_weights: Optional[Dict[str, float]] = None,
        huber_delta: float = 1.0,
    ) -> None:
        super().__init__()
        self.token_weights = token_weights or {
            "location": 1.0,
            "temporal": 1.0,
            "coupling": 1.0,
            "tail_mode": 1.0,
        }
        self.huber_delta = float(huber_delta)

    def forward(
        self,
        pred_descriptors: Dict[str, torch.Tensor],
        target_descriptors: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = next(iter(pred_descriptors.values())).device
        total = torch.zeros((), device=device, dtype=torch.float32)
        per_token: Dict[str, float] = {}
        weight_sum = 0.0

        for name, pred in pred_descriptors.items():
            if name not in target_descriptors:
                continue
            w = float(self.token_weights.get(name, 1.0))
            if w <= 0.0:
                continue
            target = target_descriptors[name].to(device=device, dtype=pred.dtype)
            loss_k = F.huber_loss(pred, target, delta=self.huber_delta, reduction="mean")
            total = total + w * loss_k
            weight_sum += w
            per_token[name] = float(loss_k.detach().item())

        if weight_sum > 0.0:
            total = total / weight_sum
        return total, per_token
