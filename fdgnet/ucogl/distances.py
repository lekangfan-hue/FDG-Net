"""UCOGL Trajectory-aware Energy Distance and benchmark distribution distances.

Core metric (Section 4.2):
  Psi(Y) = [sqrt(alpha_0) * Y_norm, sqrt(alpha_1) * Delta_1(Y_norm), ..., sqrt(alpha_L) * Delta_L(Y_norm)]
  with alpha_0 > 0 ensuring injectivity / identifiability of the trajectory transform.
  E_Psi(P_i, P_j) = [ 2 E||Psi(Y_i) - Psi(Y_j)|| - E||Psi(Y_i) - Psi(Y_i')|| - E||Psi(Y_j) - Psi(Y_j')|| ]^{1/2}

Computed via exact empirical V-statistic on GPU/CPU with strict non-negativity validation
(raises FloatingPointError if negative rounding exceeds numerical tolerance rather than hiding bugs).
Also wraps Exact Empirical W1 (LSA), Debiased Sinkhorn Divergence (explicitly labeled as entropic
divergence, NEVER exact W1), Sliced W1, and RBF-MMD as clean benchmark controls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import torch

from fdgnet.v2_2.metrics.finite_sample_distance import (
    estimate_median_bandwidth,
    exact_w1_pairs,
    make_fixed_unit_projections,
    rbf_mmd_pairs,
    sliced_w1_pairs,
)
from fdgnet.v2_2_1.oracle.distance_estimation import debiased_sinkhorn_pairs


METRIC_PROVENANCE = {
    "trajectory_energy": "Trajectory-aware Energy Distance E_Psi (exact metric in Psi-space under finite 1st moment, V-statistic)",
    "exact_w1_lsa": "Exact Empirical 1-Wasserstein via Linear Sum Assignment (strict metric on empirical clouds)",
    "debiased_sinkhorn": "Debiased Sinkhorn Divergence S_eps (entropic OT divergence; NOT exact W1)",
    "sliced_w1": "Sliced 1-Wasserstein across fixed random unit projections (metric on projected marginals)",
    "rbf_mmd": "RBF Kernel Maximum Mean Discrepancy (RKHS distance; NOT W1)",
}


@dataclass(frozen=True)
class TrajectoryMapConfig:
    """Configuration for injective multi-order temporal difference transform Psi(Y)."""

    alphas: Tuple[float, ...] = (1.0, 0.5, 0.25)  # alpha_0 (level), alpha_1 (1st diff), alpha_2 (2nd diff)
    normalize_by_sqrt_dim: bool = True

    def __post_init__(self) -> None:
        if len(self.alphas) == 0:
            raise ValueError("TrajectoryMapConfig.alphas must be non-empty")
        if float(self.alphas[0]) <= 0.0:
            raise ValueError(f"alpha_0 must be strictly positive (> 0) for identifiability, got {self.alphas[0]}")
        for idx, a in enumerate(self.alphas):
            if float(a) < 0.0:
                raise ValueError(f"alpha_{idx} must be non-negative, got {a}")


def transform_trajectories(
    clouds: np.ndarray,
    scales: np.ndarray,
    cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
) -> np.ndarray:
    """Apply injective temporal-difference map Psi(Y) to clouds [..., T, D] -> [..., D_psi].

    `scales` [D] MUST be estimated strictly on the training split only.
    """
    arr = np.asarray(clouds, dtype=np.float32)
    if arr.ndim < 2:
        raise ValueError(f"Expected clouds with shape [..., T, D], got {arr.shape}")
    s = np.maximum(np.asarray(scales, dtype=np.float32), 1e-6)
    lead_shape = arr.shape[:-2]
    T, D = arr.shape[-2], arr.shape[-1]
    if s.shape != (D,):
        raise ValueError(f"scales shape {s.shape} does not match variable dim D={D}")

    y_norm = arr / s.reshape((1,) * len(lead_shape) + (1, D))
    parts = []
    cur = y_norm
    for order, alpha in enumerate(cfg.alphas):
        if order > 0:
            if cur.shape[-2] < 2:
                raise ValueError(f"Trajectory horizon T={T} too short for difference order {order}")
            cur = np.diff(cur, axis=-2)
        w = float(np.sqrt(alpha))
        if w > 0.0:
            parts.append((w * cur).reshape(*lead_shape, -1))
    psi = np.concatenate(parts, axis=-1).astype(np.float32)
    if cfg.normalize_by_sqrt_dim:
        psi = psi / float(np.sqrt(psi.shape[-1]))
    return psi


@torch.no_grad()
def _self_l2_means(psi_t: torch.Tensor, batch_anchors: int = 32) -> torch.Tensor:
    """Compute exact V-statistic within-cloud mean pairwise L2 distance (1/M^2) sum_{a,b} ||x_a - x_b||_2."""
    n_a, m, _ = psi_t.shape
    out = torch.empty(n_a, dtype=torch.float64, device=psi_t.device)
    for s in range(0, n_a, batch_anchors):
        e = min(s + batch_anchors, n_a)
        sub = psi_t[s:e]  # [B, M, D]
        d = torch.cdist(sub, sub, p=2.0)  # [B, M, M], diagonal is 0
        out[s:e] = d.to(torch.float64).mean(dim=(1, 2))
    return out


@torch.no_grad()
def trajectory_energy_distance_pairs(
    psi_clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    device: Optional[torch.device] = None,
    neg_tol: float = 1e-4,
) -> np.ndarray:
    """Compute exact V-statistic Trajectory-aware Energy Distance E_Psi(P_i, P_j) for specified pairs.

    Input `psi_clouds` has shape [N_anchors, M, D_psi] (already mapped by `transform_trajectories`).
    Raises FloatingPointError if any squared V-statistic energy is below -neg_tol (never hides bugs).
    """
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    psi_t = torch.as_tensor(psi_clouds, dtype=torch.float32, device=dev)
    n_a, m, _ = psi_t.shape

    if m <= 64:
        b_pairs, b_anc = 2048, 128
    elif m <= 256:
        b_pairs, b_anc = 512, 64
    elif m <= 1024:
        b_pairs, b_anc = 64, 16
    elif m <= 2048:
        b_pairs, b_anc = 16, 8
    else:
        b_pairs, b_anc = 4, 4

    self_mean = _self_l2_means(psi_t, batch_anchors=b_anc)  # [N_a] float64
    pi_t = torch.as_tensor(pair_i, dtype=torch.long, device=dev)
    pj_t = torch.as_tensor(pair_j, dtype=torch.long, device=dev)

    e2 = np.empty(len(pair_i), dtype=np.float64)
    for s in range(0, len(pair_i), b_pairs):
        e = min(s + b_pairs, len(pair_i))
        ii = pi_t[s:e]
        jj = pj_t[s:e]
        d_xy = torch.cdist(psi_t[ii], psi_t[jj], p=2.0).to(torch.float64).mean(dim=(1, 2))
        val = 2.0 * d_xy - self_mean[ii] - self_mean[jj]
        e2[s:e] = val.cpu().numpy()

    min_e2 = float(np.min(e2)) if e2.size > 0 else 0.0
    if min_e2 < -float(neg_tol):
        raise FloatingPointError(
            f"V-statistic Energy Distance squared violated non-negativity beyond tolerance: min={min_e2:.3e} < -{neg_tol:.1e}"
        )
    return np.sqrt(np.maximum(e2, 0.0))


@torch.no_grad()
def trajectory_energy_distance_cross(
    psi_a: np.ndarray,
    psi_b: np.ndarray,
    device: Optional[torch.device] = None,
    neg_tol: float = 1e-4,
) -> np.ndarray:
    """Compute exact [N_a, N_b] V-statistic Energy Distance between two independent sets of clouds (possibly different M)."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    ta = torch.as_tensor(psi_a, dtype=torch.float32, device=dev)
    tb = torch.as_tensor(psi_b, dtype=torch.float32, device=dev)
    na, ma, _ = ta.shape
    nb, mb, _ = tb.shape
    m_max = max(ma, mb)
    b_anc = 64 if m_max <= 256 else (16 if m_max <= 1024 else 4)
    sa = _self_l2_means(ta, batch_anchors=b_anc)
    sb = _self_l2_means(tb, batch_anchors=b_anc)

    out = np.empty((na, nb), dtype=np.float64)
    b_pairs = 512 if m_max <= 256 else (64 if m_max <= 1024 else 8)
    for i in range(na):
        xa = ta[i : i + 1]  # [1, Ma, D]
        for s in range(0, nb, b_pairs):
            e = min(s + b_pairs, nb)
            xb = tb[s:e]  # [B, Mb, D]
            d_xy = torch.cdist(xa.expand(e - s, -1, -1), xb, p=2.0).to(torch.float64).mean(dim=(1, 2))
            e2 = 2.0 * d_xy - sa[i] - sb[s:e]
            e2_np = e2.cpu().numpy()
            if float(np.min(e2_np)) < -float(neg_tol):
                raise FloatingPointError(f"Cross Energy Distance squared negative violation: {float(np.min(e2_np)):.3e}")
            out[i, s:e] = np.sqrt(np.maximum(e2_np, 0.0))
    return out


def compute_pairwise_distances(
    clouds: np.ndarray,
    scales: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    metric: str = "trajectory_energy",
    traj_cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
    sinkhorn_reg: float = 0.05,
    n_sliced_proj: int = 128,
    mmd_bandwidth: Optional[float] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> np.ndarray:
    """Compute pairwise distances between [N, M, T, D] clouds under any of the 5 UCOGL metrics."""
    if metric == "trajectory_energy":
        psi = transform_trajectories(clouds, scales, cfg=traj_cfg)
        return trajectory_energy_distance_pairs(psi, pair_i, pair_j, device=device)

    # Standard scaled flattened trajectory clouds for W1 / Sinkhorn / Sliced W1 / RBF-MMD controls
    arr = np.asarray(clouds, dtype=np.float32)
    n, m, T, D = arr.shape
    inv_s = (1.0 / np.maximum(np.asarray(scales, dtype=np.float32), 1e-6))[None, None, None, :]
    flat = (arr * inv_s).reshape(n, m, T * D)

    if metric == "exact_w1_lsa":
        return exact_w1_pairs(flat, pair_i, pair_j, normalize_dim=True, max_workers=12)
    if metric == "debiased_sinkhorn":
        return debiased_sinkhorn_pairs(flat, pair_i, pair_j, reg=sinkhorn_reg, n_iters=50, device=device, normalize_dim=True)
    if metric == "sliced_w1":
        proj = make_fixed_unit_projections(T * D, max_projections=n_sliced_proj, seed=seed)
        return sliced_w1_pairs(flat, pair_i, pair_j, proj, device=device)
    if metric == "rbf_mmd":
        bw = mmd_bandwidth if mmd_bandwidth is not None else estimate_median_bandwidth(flat, seed=seed)
        return rbf_mmd_pairs(flat, pair_i, pair_j, bandwidth=bw, device=device, normalize_dim=True)
    raise ValueError(f"Unknown UCOGL metric '{metric}'. Allowed: {tuple(METRIC_PROVENANCE.keys())}")


def compute_distance_matrix(
    clouds: np.ndarray,
    scales: np.ndarray,
    metric: str = "trajectory_energy",
    traj_cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
    group_ids: Optional[np.ndarray] = None,
    sinkhorn_reg: float = 0.05,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> np.ndarray:
    """Compute symmetric [N, N] distance matrix (optionally restricted to within-condition pairs)."""
    n = int(clouds.shape[0])
    pi, pj = np.triu_indices(n, k=1)
    if group_ids is not None:
        wm = group_ids[pi] == group_ids[pj]
        pi, pj = pi[wm], pj[wm]
    vals = compute_pairwise_distances(
        clouds, scales, pi, pj, metric=metric, traj_cfg=traj_cfg, sinkhorn_reg=sinkhorn_reg, device=device, seed=seed
    )
    mat = np.zeros((n, n), dtype=np.float32)
    mat[pi, pj] = vals.astype(np.float32)
    mat[pj, pi] = vals.astype(np.float32)
    return mat


def trajectory_energy_distance_matrix(
    clouds: np.ndarray,
    scales: np.ndarray,
    traj_cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
    group_ids: Optional[np.ndarray] = None,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Convenience wrapper for symmetric Trajectory-aware Energy Distance matrix."""
    return compute_distance_matrix(
        clouds, scales, metric="trajectory_energy", traj_cfg=traj_cfg, group_ids=group_ids, device=device
    )
