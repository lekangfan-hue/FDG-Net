"""Phase A & B: Distribution distance estimators (Exact W1, Debiased Sinkhorn Divergence, Sliced W1, Energy, RBF-MMD).

Strictly distinguishes each estimator's statistical target:
  - Exact Empirical W1 (Linear Sum Assignment on L2/sqrt(d) ground metric)
  - Debiased Sinkhorn Divergence: S_eps(P, Q) = OT_eps(P, Q) - 0.5*OT_eps(P, P) - 0.5*OT_eps(Q, Q)
    (strictly 0 when P == Q, unbiased entropic transport divergence; still explicitly labeled Sinkhorn!)
  - Sliced W1, Energy Distance, and RBF-MMD (reused from V2.2 without modifying V2.2 files!)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

# Clean provenance reuse of V2.2 distance primitives (never mutating fdgnet/v2_2/)
from fdgnet.v2_2.metrics.finite_sample_distance import (
    energy_distance_pairs,
    estimate_median_bandwidth,
    exact_w1_pair,
    exact_w1_pairs,
    make_fixed_unit_projections,
    rbf_mmd_pairs,
    sliced_w1_pairs,
)


@torch.no_grad()
def _sinkhorn_dual_cost_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    reg: float,
    n_iters: int,
    inv_sqrt_d: float,
) -> torch.Tensor:
    """Compute entropic OT dual potential value OT_eps(x, y) = <a, f> + <b, g> for batched [B, M, D] clouds.

    Uses the standard symmetric dual objective so S_eps(P, Q) = OT_eps(P, Q) - 0.5*(OT_eps(P, P) + OT_eps(Q, Q))
    is guaranteed non-negative and strictly zero when P == Q (Feydy et al., AISTATS 2019).
    """
    bsz, m, _ = x.shape
    cost = torch.cdist(x, y, p=2.0) * inv_sqrt_d  # [B, M, M]
    neg_c = -cost / float(reg)
    log_a = torch.full((1, m), -float(np.log(m)), device=x.device, dtype=x.dtype)
    f = torch.zeros((bsz, m), device=x.device, dtype=x.dtype)
    g = torch.zeros((bsz, m), device=x.device, dtype=x.dtype)
    for _ in range(int(n_iters)):
        f = -float(reg) * torch.logsumexp(neg_c + (g / float(reg))[:, None, :] + log_a[:, None, :], dim=2)
        g = -float(reg) * torch.logsumexp(neg_c + (f / float(reg))[:, :, None] + log_a[:, :, None], dim=1)
    # Dual OT_eps = mean_i f_i + mean_j g_j
    return f.mean(dim=1) + g.mean(dim=1)


@torch.no_grad()
def debiased_sinkhorn_pairs(
    clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    reg: float = 0.05,
    n_iters: int = 50,
    device: Optional[torch.device] = None,
    normalize_dim: bool = True,
) -> np.ndarray:
    """Compute Debiased Sinkhorn Divergence S_eps(P_i, P_j) = OT_eps(P_i, P_j) - 0.5*(OT_eps(P_i, P_i) + OT_eps(P_j, P_j)).

    Guaranteed S_eps(P, P) == 0 and avoids entropic blurring bias of raw Sinkhorn.
    Explicitly distinct from Exact Empirical W1 (never mislabeled as exact W1).
    """
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    t_clouds = torch.as_tensor(clouds, dtype=torch.float32, device=dev)  # [A, M, D]
    n_anchors, m, dim = clouds.shape
    inv_sqrt_d = 1.0 / float(np.sqrt(dim)) if normalize_dim else 1.0

    if m <= 64:
        batch_pairs = 1024
    elif m <= 128:
        batch_pairs = 384
    elif m <= 256:
        batch_pairs = 160
    elif m <= 512:
        batch_pairs = 64
    elif m <= 1024:
        batch_pairs = 16
    elif m <= 2048:
        batch_pairs = 6
    else:
        batch_pairs = 2

    # 1. Self-transport terms OT_eps(P_a, P_a) computed once per anchor
    self_ot = np.empty(n_anchors, dtype=np.float64)
    for s in range(0, n_anchors, batch_pairs):
        e = min(s + batch_pairs, n_anchors)
        xa = t_clouds[s:e]
        self_ot[s:e] = _sinkhorn_dual_cost_batch(xa, xa, reg=reg, n_iters=n_iters, inv_sqrt_d=inv_sqrt_d).cpu().numpy()

    # 2. Cross-transport terms OT_eps(P_i, P_j)
    pi_t = torch.as_tensor(pair_i, dtype=torch.long, device=dev)
    pj_t = torch.as_tensor(pair_j, dtype=torch.long, device=dev)
    out = np.empty(len(pair_i), dtype=np.float64)
    for s in range(0, len(pair_i), batch_pairs):
        e = min(s + batch_pairs, len(pair_i))
        xi = t_clouds[pi_t[s:e]]
        xj = t_clouds[pj_t[s:e]]
        cross = _sinkhorn_dual_cost_batch(xi, xj, reg=reg, n_iters=n_iters, inv_sqrt_d=inv_sqrt_d).cpu().numpy()
        vals = cross - 0.5 * (self_ot[pair_i[s:e]] + self_ot[pair_j[s:e]])
        out[s:e] = np.maximum(vals, 0.0)
    return out


__all__ = [
    "debiased_sinkhorn_pairs",
    "energy_distance_pairs",
    "estimate_median_bandwidth",
    "exact_w1_pair",
    "exact_w1_pairs",
    "make_fixed_unit_projections",
    "rbf_mmd_pairs",
    "sliced_w1_pairs",
]
