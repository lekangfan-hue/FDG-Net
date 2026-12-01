"""Temporal Encoder with multi-scale patch embedding and native PyTorch Transformer."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Standard deterministic sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TemporalEncoder(nn.Module):
    """Multi-scale Patch + Transformer encoder for multivariate history X [B, H, D]."""

    def __init__(
        self,
        num_variables: int,
        history_length: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        patch_size: int = 8,
        patch_stride: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_variables = num_variables
        self.history_length = history_length
        self.hidden_dim = hidden_dim

        # Fine-scale patch convolution over time
        fine_k = min(patch_size, history_length)
        fine_s = max(min(patch_stride, fine_k), 1)
        self.fine_patch = nn.Conv1d(
            in_channels=num_variables,
            out_channels=hidden_dim,
            kernel_size=fine_k,
            stride=fine_s,
        )

        # Coarse-scale patch convolution over time
        coarse_k = min(max(patch_size * 2, fine_k), history_length)
        coarse_s = max(min(patch_size, coarse_k), 1)
        self.coarse_patch = nn.Conv1d(
            in_channels=num_variables,
            out_channels=hidden_dim,
            kernel_size=coarse_k,
            stride=coarse_s,
        )

        # Scale indicator embeddings so Transformer distinguishes fine vs coarse patches
        self.scale_embed = nn.Embedding(2, hidden_dim)
        self.pos_enc = SinusoidalPositionalEncoding(hidden_dim, max_len=512)
        self.in_norm = nn.LayerNorm(hidden_dim)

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
        """Encode X [B, H, D] into multi-scale temporal tokens [B, L_t, hidden_dim]."""
        # Conv1d expects [B, D, H]
        x_ch = history.transpose(1, 2)
        fine_tok = self.fine_patch(x_ch).transpose(1, 2)  # [B, L_f, d]
        coarse_tok = self.coarse_patch(x_ch).transpose(1, 2)  # [B, L_c, d]

        fine_tok = self.pos_enc(fine_tok) + self.scale_embed.weight[0].view(1, 1, -1)
        coarse_tok = self.pos_enc(coarse_tok) + self.scale_embed.weight[1].view(1, 1, -1)

        tokens = torch.cat([fine_tok, coarse_tok], dim=1)
        tokens = self.in_norm(tokens)
        tokens = self.transformer(tokens)
        return self.out_norm(tokens)
