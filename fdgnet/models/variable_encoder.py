"""Variable Encoder treating each variable as an attention token for cross-variable coupling."""

from __future__ import annotations

import torch
import torch.nn as nn


class VariableEncoder(nn.Module):
    """Encodes each variable's historical series and applies inter-variable Self-Attention."""

    def __init__(
        self,
        num_variables: int,
        history_length: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_variables = num_variables
        self.history_length = history_length
        self.hidden_dim = hidden_dim

        # Raw history [H] + observable per-variable summary stats (mean, std, last, recent_std, abs_diff, q90-q10)
        stat_dim = 6
        self.var_proj = nn.Sequential(
            nn.Linear(history_length + stat_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.var_id_embed = nn.Embedding(num_variables, hidden_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Encode X [B, H, D] into variable tokens [B, D, hidden_dim]."""
        B, H, D = history.shape
        x_var = history.transpose(1, 2)  # [B, D, H]

        mean = x_var.mean(dim=-1, keepdim=True)
        std = x_var.std(dim=-1, keepdim=True).clamp(min=1e-5)
        last = x_var[:, :, -1:]
        recent_len = max(H // 4, 2)
        recent_std = x_var[:, :, -recent_len:].std(dim=-1, keepdim=True).clamp(min=1e-5)
        abs_diff = (x_var[:, :, 1:] - x_var[:, :, :-1]).abs().mean(dim=-1, keepdim=True)
        spread = (
            torch.quantile(x_var, 0.9, dim=-1, keepdim=True)
            - torch.quantile(x_var, 0.1, dim=-1, keepdim=True)
        )

        feats = torch.cat([x_var, mean, std, last, recent_std, abs_diff, spread], dim=-1)
        tokens = self.var_proj(feats)

        var_ids = torch.arange(D, device=history.device)
        tokens = tokens + self.var_id_embed(var_ids).unsqueeze(0)
        tokens = self.transformer(tokens)
        return self.out_norm(tokens)
