"""Regime Encoder using pre-horizon summary statistics, condition C, time u, and Soft Regime Gate."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class RegimeEncoder(nn.Module):
    """Encodes observable operating state and soft latent regime weights strictly from past info."""

    def __init__(
        self,
        num_variables: int,
        condition_dim: int,
        hidden_dim: int = 128,
        num_regime_prototypes: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_variables = num_variables
        self.condition_dim = condition_dim
        self.hidden_dim = hidden_dim
        self.num_regime_prototypes = num_regime_prototypes

        # Pre-horizon observable features:
        # last (D), mean (D), std (D), recent12_std (D), recent4_std (D),
        # velocity (D), mean_abs_diff (D), recent_abs_diff (D),
        # recent_kurt_proxy (D), condition (q), time_pos + 4 Fourier harmonics (5)
        in_dim = 9 * num_variables + condition_dim + 5

        self.feature_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # Soft Regime Gate over learnable regime prototype vectors
        self.gate_logits = nn.Linear(hidden_dim, num_regime_prototypes)
        self.regime_prototypes = nn.Parameter(
            torch.randn(num_regime_prototypes, hidden_dim) * 0.02
        )
        self.fuse_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(condition_dim + 5, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

    def forward(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        time_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return regime tokens [B, 2, hidden_dim] and soft regime gate weights [B, G]."""
        B, H, D = history.shape
        if time_position.ndim == 1:
            u = time_position.unsqueeze(-1)
        else:
            u = time_position

        last_state = history[:, -1, :]
        hist_mean = history.mean(dim=1)
        hist_std = history.std(dim=1).clamp(min=1e-5)

        recent_len = max(H // 4, 2)
        recent_std = history[:, -recent_len:, :].std(dim=1).clamp(min=1e-5)
        short_len = min(4, H)
        short_std = history[:, -short_len:, :].std(dim=1).clamp(min=1e-5)

        step_back = min(8, H - 1)
        velocity = (history[:, -1, :] - history[:, -1 - step_back, :]) / max(step_back, 1)
        diffs = history[:, 1:, :] - history[:, :-1, :]
        mean_abs_diff = diffs.abs().mean(dim=1)
        recent_abs_diff = diffs[:, -min(8, diffs.size(1)) :, :].abs().mean(dim=1)

        # Observable standardized tail/spike energy in history
        z_hist = (history - hist_mean.unsqueeze(1)) / hist_std.unsqueeze(1)
        tail_energy = (z_hist.abs() > 2.0).float().mean(dim=1)

        two_pi_u = 2.0 * math.pi * u
        u_feats = torch.cat(
            [
                u,
                torch.sin(two_pi_u),
                torch.cos(two_pi_u),
                torch.sin(2.0 * two_pi_u),
                torch.cos(2.0 * two_pi_u),
            ],
            dim=-1,
        )

        raw_feats = torch.cat(
            [
                last_state,
                hist_mean,
                hist_std,
                recent_std,
                short_std,
                velocity,
                mean_abs_diff,
                recent_abs_diff,
                tail_energy,
                condition,
                u_feats,
            ],
            dim=-1,
        )

        h = self.feature_mlp(raw_feats)  # [B, hidden_dim]
        gate = torch.softmax(self.gate_logits(h), dim=-1)  # [B, G]
        regime_vec = gate @ self.regime_prototypes  # [B, hidden_dim]
        regime_token = self.fuse_proj(torch.cat([h, regime_vec], dim=-1))
        cond_token = self.cond_proj(torch.cat([condition, u_feats], dim=-1))

        tokens = torch.stack([regime_token, cond_token], dim=1)  # [B, 2, hidden_dim]
        return tokens, gate
