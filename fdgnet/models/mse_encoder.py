"""Baseline B: MSE Forecasting Encoder sharing DGCE's historical encoder backbone."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.models.regime_encoder import RegimeEncoder
from fdgnet.models.temporal_encoder import TemporalEncoder
from fdgnet.models.variable_encoder import VariableEncoder


class SharedHistoryBackbone(nn.Module):
    """Shared Temporal + Variable + Regime backbone for fair Baseline B / C comparison."""

    def __init__(
        self,
        num_variables: int,
        history_length: int,
        condition_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        patch_size: int = 8,
        patch_stride: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.temporal_encoder = TemporalEncoder(
            num_variables=num_variables,
            history_length=history_length,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            patch_size=patch_size,
            patch_stride=patch_stride,
            dropout=dropout,
        )
        self.variable_encoder = VariableEncoder(
            num_variables=num_variables,
            history_length=history_length,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.regime_encoder = RegimeEncoder(
            num_variables=num_variables,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.pool_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 4),
            nn.LayerNorm(hidden_dim * 4),
            nn.GELU(),
        )

    def forward(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        time_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_tok = self.temporal_encoder(history)
        v_tok = self.variable_encoder(history)
        r_tok, _ = self.regime_encoder(history, condition, time_position)

        t_mean = t_tok.mean(dim=1)
        t_last = t_tok[:, -1, :]
        v_mean = v_tok.mean(dim=1)
        r_mean = r_tok.mean(dim=1)

        pooled = self.pool_proj(torch.cat([t_mean, t_last, v_mean, r_mean], dim=-1))
        tokens = pooled.view(history.size(0), 4, self.hidden_dim)
        embedding = F.normalize(pooled, p=2, dim=-1, eps=1e-8)
        return tokens, embedding


class MSEEncoder(nn.Module):
    """Baseline B: trained strictly with L_MSE = ||Y_hat - Y||_2^2."""

    def __init__(
        self,
        num_variables: int,
        history_length: int,
        prediction_length: int,
        condition_dim: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        patch_size: int = 8,
        patch_stride: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.prediction_length = prediction_length
        self.num_variables = num_variables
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
        self.forecast_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, prediction_length * num_variables),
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
        flat_tokens = out["tokens"].reshape(history.size(0), -1)
        pred = self.forecast_head(flat_tokens).view(
            history.size(0), self.prediction_length, self.num_variables
        )
        out["prediction"] = pred
        return out
