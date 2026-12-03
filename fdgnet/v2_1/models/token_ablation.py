"""Phase C2: Eight Distribution Token ablation variants (A-H) + parameter-matched control & profiling."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn

from fdgnet.models.dgce import DGCE


# Eight canonical Token Ablation configurations (Section 8.1)
TOKEN_ABLATION_SPECS: Dict[str, Dict[str, Any]] = {
    "A_full_tokens": {"active_tokens": ["location", "temporal", "coupling", "tail_mode"], "hidden_dim": 128},
    "B_remove_location": {"active_tokens": ["temporal", "coupling", "tail_mode"], "hidden_dim": 128},
    "C_remove_temporal": {"active_tokens": ["location", "coupling", "tail_mode"], "hidden_dim": 128},
    "D_remove_coupling": {"active_tokens": ["location", "temporal", "tail_mode"], "hidden_dim": 128},
    "E_remove_tail_mode": {"active_tokens": ["location", "temporal", "coupling"], "hidden_dim": 128},
    "F_only_temporal": {"active_tokens": ["temporal"], "hidden_dim": 128},
    "G_only_coupling": {"active_tokens": ["coupling"], "hidden_dim": 128},
    "H_temporal_coupling": {"active_tokens": ["temporal", "coupling"], "hidden_dim": 128},
    # Parameter-matched single-token control (Section 8.3) to isolate token specialization from parameter count
    "F_only_temporal_param_matched": {"active_tokens": ["temporal"], "hidden_dim": 136},
}


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_linear_conv_flops(
    model: nn.Module,
    history_length: int = 48,
    num_variables: int = 5,
    condition_dim: int = 4,
) -> int:
    """Estimate single-sample forward MACs/FLOPs across Linear & Conv1d layers via forward hooks."""
    flops = 0
    handles = []

    def _linear_hook(mod: nn.Linear, inp: tuple, out: torch.Tensor) -> None:
        nonlocal flops
        x = inp[0]
        n_pos = int(x.numel() // max(mod.in_features, 1))
        flops += 2 * n_pos * mod.in_features * mod.out_features

    def _conv1d_hook(mod: nn.Conv1d, inp: tuple, out: torch.Tensor) -> None:
        nonlocal flops
        # out: [B, C_out, L_out]
        flops += 2 * int(out.numel()) * (mod.in_channels // mod.groups) * mod.kernel_size[0]

    for m in model.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))
        elif isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(_conv1d_hook))

    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        h = torch.zeros(1, history_length, num_variables, device=device)
        c = torch.zeros(1, condition_dim, device=device)
        u = torch.full((1, 1), 0.5, device=device)
        model.encode(h, c, u)
    for hd in handles:
        hd.remove()
    if was_training:
        model.train()
    return int(flops)


def build_token_ablation_dgce(
    variant_name: str,
    num_variables: int,
    history_length: int,
    condition_dim: int,
    descriptor_dims: Dict[str, int],
    num_heads: int = 4,
    num_layers: int = 2,
    patch_size: int = 8,
    patch_stride: int = 4,
    dropout: float = 0.1,
) -> tuple[DGCE, Dict[str, Any]]:
    """Build a DGCE variant with active_tokens and return (model, architecture_profile)."""
    if variant_name not in TOKEN_ABLATION_SPECS:
        raise ValueError(f"Unknown token ablation '{variant_name}'. Valid: {list(TOKEN_ABLATION_SPECS.keys())}")
    spec = TOKEN_ABLATION_SPECS[variant_name]
    hidden_dim = int(spec["hidden_dim"])
    active_tokens: List[str] = list(spec["active_tokens"])

    model = DGCE(
        num_variables=num_variables,
        history_length=history_length,
        condition_dim=condition_dim,
        descriptor_dims=descriptor_dims,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        patch_size=patch_size,
        patch_stride=patch_stride,
        dropout=dropout,
        active_tokens=active_tokens,
    )
    profile = {
        "variant": variant_name,
        "active_tokens": active_tokens,
        "num_active_tokens": len(active_tokens),
        "hidden_dim": hidden_dim,
        "embedding_dim": len(active_tokens) * hidden_dim,
        "trainable_params": count_trainable_parameters(model),
        "approx_forward_flops": estimate_linear_conv_flops(
            model, history_length=history_length, num_variables=num_variables, condition_dim=condition_dim
        ),
    }
    return model, profile
