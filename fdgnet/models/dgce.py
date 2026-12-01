"""DGCE: Distribution Geometry-aware Condition Encoder."""

from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from fdgnet.models.distribution_tokens import DistributionTokensModule, TOKEN_NAMES
from fdgnet.models.regime_encoder import RegimeEncoder
from fdgnet.models.temporal_encoder import TemporalEncoder
from fdgnet.models.variable_encoder import VariableEncoder


class DGCE(nn.Module):
    """Full DGCE combining Temporal, Variable, Regime encoders and four Distribution Tokens."""

    def __init__(
        self,
        num_variables: int,
        history_length: int,
        condition_dim: int,
        descriptor_dims: Dict[str, int],
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        patch_size: int = 8,
        patch_stride: int = 4,
        dropout: float = 0.1,
        active_tokens: Sequence[str] = TOKEN_NAMES,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.active_tokens = [t for t in TOKEN_NAMES if t in active_tokens]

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

        # Branch-type embeddings (0: temporal, 1: variable, 2: regime)
        self.branch_embed = nn.Embedding(3, hidden_dim)
        self.fusion_norm = nn.LayerNorm(hidden_dim)

        self.distribution_tokens = DistributionTokensModule(
            hidden_dim=hidden_dim,
            descriptor_dims=descriptor_dims,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            active_tokens=self.active_tokens,
        )

    def encode(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        time_position: torch.Tensor,
    ) -> Dict[str, Any]:
        """Unified representation interface returning tokens, L2-normalized embedding, descriptors."""
        t_tok = self.temporal_encoder(history) + self.branch_embed.weight[0].view(1, 1, -1)
        v_tok = self.variable_encoder(history) + self.branch_embed.weight[1].view(1, 1, -1)
        r_tok, regime_gate = self.regime_encoder(history, condition, time_position)
        r_tok = r_tok + self.branch_embed.weight[2].view(1, 1, -1)

        memory = self.fusion_norm(torch.cat([t_tok, v_tok, r_tok], dim=1))
        tokens, descriptors = self.distribution_tokens(memory)  # [B, K_active, d]

        # Section 5.1: z_i = Normalize(Flatten(Z_i))
        flat = tokens.reshape(tokens.size(0), -1)
        embedding = F.normalize(flat, p=2, dim=-1, eps=1e-8)

        return {
            "tokens": tokens,
            "embedding": embedding,
            "descriptors": descriptors,
            "regime_gate": regime_gate,
        }

    def forward(
        self,
        history: torch.Tensor,
        condition: torch.Tensor,
        time_position: torch.Tensor,
    ) -> Dict[str, Any]:
        return self.encode(history, condition, time_position)
