"""Four learnable Distribution Query Tokens with Cross-Attention and independent descriptor heads."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn


TOKEN_NAMES: List[str] = ["location", "temporal", "coupling", "tail_mode"]


class CrossAttentionBlock(nn.Module):
    """Pre-norm Multi-Head Cross-Attention + Self-Attention + FFN block for Distribution Queries."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.q_norm1 = nn.LayerNorm(hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)

        self.q_norm2 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop2 = nn.Dropout(dropout)

        self.q_norm3 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q1 = self.q_norm1(queries)
        kv = self.kv_norm(memory)
        attn_out, _ = self.cross_attn(q1, kv, kv, need_weights=False)
        queries = queries + self.drop1(attn_out)

        q2 = self.q_norm2(queries)
        sa_out, _ = self.self_attn(q2, q2, q2, need_weights=False)
        queries = queries + self.drop2(sa_out)

        queries = queries + self.ffn(self.q_norm3(queries))
        return queries


class DistributionTokensModule(nn.Module):
    """Four Distribution Query Tokens (Location, Temporal, Coupling, Tail-Mode) + separate heads."""

    def __init__(
        self,
        hidden_dim: int,
        descriptor_dims: Dict[str, int],
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        active_tokens: Sequence[str] = TOKEN_NAMES,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.active_tokens = [t for t in TOKEN_NAMES if t in active_tokens]
        if not self.active_tokens:
            raise ValueError("active_tokens must contain at least one valid token name.")

        # Four explicit learnable query parameters
        self.location_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.temporal_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.coupling_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.tail_mode_query = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)

        self.blocks = nn.ModuleList(
            [CrossAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        # Independent prediction head per Distribution Token
        self.heads = nn.ModuleDict()
        for name in TOKEN_NAMES:
            out_dim = int(descriptor_dims[name])
            self.heads[name] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, out_dim),
            )

    def _query_bank(self, batch_size: int) -> torch.Tensor:
        all_queries = {
            "location": self.location_query,
            "temporal": self.temporal_query,
            "coupling": self.coupling_query,
            "tail_mode": self.tail_mode_query,
        }
        selected = [all_queries[name] for name in self.active_tokens]
        return torch.cat(selected, dim=1).expand(batch_size, -1, -1)

    def forward(self, memory: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Extract active distribution tokens [B, K_active, d] and per-token descriptor predictions."""
        B = memory.size(0)
        q = self._query_bank(B)
        for block in self.blocks:
            q = block(q, memory)
        tokens = self.final_norm(q)  # [B, K_active, hidden_dim]

        descriptors: Dict[str, torch.Tensor] = {}
        for idx, name in enumerate(self.active_tokens):
            descriptors[name] = self.heads[name](tokens[:, idx, :])

        return tokens, descriptors
