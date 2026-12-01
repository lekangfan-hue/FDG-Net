"""Baseline C: Self-Supervised Contrastive Encoder with order-preserving augmentations."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.models.mse_encoder import SharedHistoryBackbone


def augment_time_series(
    history: torch.Tensor,
    condition: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply time-order-preserving augmentations (Jitter, Scaling, Time Masking, Channel Dropout, Crop).

    Time order is strictly preserved; time steps are never shuffled.
    """
    B, H, D = history.shape
    device = history.device
    x = history.clone()
    c = condition.clone()

    # 1. Jitter
    x = x + 0.08 * torch.randn_like(x)
    c = c + 0.05 * torch.randn_like(c)

    # 2. Per-channel smooth scaling
    scale = 1.0 + 0.15 * torch.randn((B, 1, D), device=device)
    x = x * scale.clamp(0.7, 1.3)

    # 3. Contiguous Time Masking (10-20% window zeroed, preserving order)
    mask_len = max(int(0.15 * H), 2)
    starts = torch.randint(0, max(H - mask_len, 1), (B,), device=device)
    for b in range(B):
        s = int(starts[b].item())
        x[b, s : s + mask_len, :] = 0.0

    # 4. Channel Dropout (drop 1 random channel with prob 0.35)
    if D > 1:
        drop_flag = torch.rand(B, device=device) < 0.35
        drop_ch = torch.randint(0, D, (B,), device=device)
        for b in range(B):
            if drop_flag[b]:
                x[b, :, int(drop_ch[b].item())] = 0.0

    # 5. Order-preserving Random Crop + linear interpolation back to length H
    crop_len = max(int(0.85 * H), 4)
    if crop_len < H:
        c_start = int(torch.randint(0, H - crop_len + 1, (1,), device=device).item())
        cropped = x[:, c_start : c_start + crop_len, :].transpose(1, 2)  # [B, D, crop_len]
        resized = F.interpolate(cropped, size=H, mode="linear", align_corners=False)
        x = resized.transpose(1, 2)

    return x, c


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric NT-Xent contrastive loss over two normalized projection views [B, P]."""
    B = z1.size(0)
    z1 = F.normalize(z1, p=2, dim=-1, eps=1e-8)
    z2 = F.normalize(z2, p=2, dim=-1, eps=1e-8)
    reps = torch.cat([z1, z2], dim=0)  # [2B, P]
    sim = (reps @ reps.T) / temperature
    mask = torch.eye(2 * B, device=z1.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, -1e9)

    labels = torch.cat(
        [
            torch.arange(B, 2 * B, device=z1.device),
            torch.arange(0, B, device=z1.device),
        ],
        dim=0,
    )
    return F.cross_entropy(sim, labels)


class SSLEncoder(nn.Module):
    """Baseline C: Self-supervised NT-Xent encoder sharing DGCE's historical backbone."""

    def __init__(
        self,
        num_variables: int,
        history_length: int,
        condition_dim: int,
        hidden_dim: int = 128,
        projection_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        patch_size: int = 8,
        patch_stride: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = SharedHistoryBackbone(
            num_variables=num_variables,
            history_length=history_length,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            patch_size=patch_size,
            patch_stride=patch_stride,
            dropout=dropout,
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, projection_dim),
        )

    def encode(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        time_position: torch.Tensor,
    ) -> Dict[str, Any]:
        tokens, embedding = self.backbone(history, condition, time_position)
        return {
            "tokens": tokens,
            "embedding": embedding,
            "descriptors": {},
        }

    def forward(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        time_position: torch.Tensor,
    ) -> Dict[str, Any]:
        out = self.encode(history, condition, time_position)
        proj = self.projector(out["tokens"].reshape(history.size(0), -1))
        out["projection"] = F.normalize(proj, p=2, dim=-1, eps=1e-8)
        return out
