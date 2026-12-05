"""UCOGL Finite-Sample MC Supervision: Strictly Separating Task A (Pooled Point Estimate) and Task B (Ordinal Reliability).

Exact Section 4.3 formulation:
  For each anchor i, generate R strictly independent MC sample batches S_i^{(1)}, ..., S_i^{(R)},
  each of size M (total budget B = R * M).

  Task A — Pooled Point Estimate:
    d_hat_pool(i, j) = E_hat( union_r S_i^{(r)}, union_r S_j^{(r)} )
    (NEVER computed as the simple average of small-batch distances!)

  Task B — Ordinal Reliability Estimation (REQUIRES R >= 2):
    g_{ijk}^{(r)} = d_hat^{(r)}(i, k) - d_hat^{(r)}(i, j)
    s_{ijk}^{(r)} = 1 if g > 0, 0 if g < 0, 0.5 if g == 0
    p_hat_{ijk} = (1/R) sum_{r=1}^R s_{ijk}^{(r)}
    q_hat_{ijk} = max(p_hat_{ijk}, 1 - p_hat_{ijk})
    q^L_{ijk}   = max(0.5, q_hat_{ijk} - sqrt(ln(2/delta) / (2R)))   [Hoeffding conservative lower bound]
    w_{ijk}     = (2 * q^L_{ijk} - 1)^gamma

Note: q^L_{ijk} is strictly a conservative statistical lower bound on replicate-ordering consistency
q*_{ijk} = P(s_{ijk}^{(r)} = 1), NOT directly the true population ordering probability without bias control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from fdgnet.ucogl.distances import TrajectoryMapConfig, compute_distance_matrix
from fdgnet.v2_2_1.oracle.posterior_sampling import sample_posterior_mixture_futures


@dataclass
class MCSupervisionBundle:
    """Holds both Task A (Pooled), Ensemble (for ablation), and Task B (R independent replicates) at equal budget B=R*M."""

    dist_pooled: np.ndarray     # [N, N] Task A: true pooled distance over all B = R*M samples
    dist_ensemble: np.ndarray   # [N, N] simple mean of R replicate matrices (explicit ablation control only)
    dist_reps: np.ndarray       # [R, N, N] Task B: R strictly independent replicate matrices
    n_reps: int
    mc_per_rep: int
    total_budget: int
    metric: str
    stream_seeds: Tuple[int, ...]


def hoeffding_lower_bound(q_hat: torch.Tensor, n_reps: int, delta: float = 0.10) -> torch.Tensor:
    """Compute Hoeffding conservative lower bound q^L = max(0.5, q_hat - sqrt(ln(2/delta) / (2R)))."""
    if int(n_reps) < 2:
        raise ValueError(f"Reliability estimation requires R >= 2 independent replicates; R={n_reps} cannot estimate reliability.")
    if not (0.0 < float(delta) < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    radius = float(np.sqrt(np.log(2.0 / float(delta)) / (2.0 * float(n_reps))))
    return torch.clamp(q_hat - radius, min=0.5)


def estimate_triplet_reliability(
    dist_reps_batch: torch.Tensor,
    i: torch.Tensor,
    j: torch.Tensor,
    k: torch.Tensor,
    delta: float = 0.10,
    gamma: float = 1.0,
    tie_eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Compute exact UCOGL Task B quantities (p_hat, q_hat, q_lower, w_ucogl, w_emp) for triplets (i, j, k).

    `dist_reps_batch` has shape [R, B, B] with R >= 2 strictly independent MC replicates.
    """
    if dist_reps_batch.ndim != 3:
        raise ValueError(f"Expected dist_reps_batch [R, B, B], got {tuple(dist_reps_batch.shape)}")
    r_count = int(dist_reps_batch.shape[0])
    if r_count < 2:
        raise ValueError(f"Task B ordinal reliability requires R >= 2 independent replicates, got R={r_count}")
    if float(gamma) < 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")

    # g_{ijk}^{(r)} = d_ik^{(r)} - d_ij^{(r)}  [R, T]
    g = dist_reps_batch[:, i, k] - dist_reps_batch[:, i, j]
    s = torch.where(
        g > tie_eps,
        torch.ones_like(g),
        torch.where(g < -tie_eps, torch.zeros_like(g), torch.full_like(g, 0.5)),
    )
    p_hat = s.mean(dim=0)                                        # [T] in [0, 1]
    q_hat = torch.maximum(p_hat, 1.0 - p_hat)                    # [T] in [0.5, 1]
    q_lower = hoeffding_lower_bound(q_hat, n_reps=r_count, delta=delta)  # [T] in [0.5, 1]

    # Continuous reliability weight w_ijk = (2 q^L - 1)^gamma (and empirical ablation weight (2 q_hat - 1)^gamma)
    raw_ucogl = torch.clamp(2.0 * q_lower - 1.0, min=0.0, max=1.0)
    raw_emp = torch.clamp(2.0 * q_hat - 1.0, min=0.0, max=1.0)
    w_ucogl = raw_ucogl.pow(float(gamma)) if gamma != 1.0 else raw_ucogl
    w_emp = raw_emp.pow(float(gamma)) if gamma != 1.0 else raw_emp

    return {
        "p_hat": p_hat,
        "q_hat": q_hat,
        "q_lower": q_lower,
        "w_ucogl": w_ucogl,
        "w_emp": w_emp,
        "n_reps": torch.tensor(r_count, device=dist_reps_batch.device),
    }


def sample_independent_mc_replicates(
    oracle: Any,
    histories: np.ndarray,
    conditions: np.ndarray,
    posteriors: np.ndarray,
    n_reps: int,
    mc_per_rep: int,
    base_seed_offset: int,
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """Generate [R, N, M, T, D] strictly independent future trajectory clouds (disjoint RNG seed per rep & anchor)."""
    n_a = int(histories.shape[0])
    out = np.empty((int(n_reps), n_a, int(mc_per_rep), oracle.T, oracle.D), dtype=np.float32)
    rep_seeds = []
    for r in range(int(n_reps)):
        r_seed = int(base_seed_offset) + r * 1_000_003
        rep_seeds.append(r_seed)
        for a in range(n_a):
            out[r, a] = sample_posterior_mixture_futures(
                oracle,
                histories[a],
                conditions[a],
                n_mc=int(mc_per_rep),
                seed=r_seed + a * 97,
                posterior=posteriors[a],
            )
    return out, tuple(rep_seeds)


def compute_pooled_and_replicate_distances(
    oracle: Any,
    histories: np.ndarray,
    conditions: np.ndarray,
    posteriors: np.ndarray,
    scales: np.ndarray,
    n_reps: int,
    mc_per_rep: int,
    base_seed_offset: int,
    metric: str = "trajectory_energy",
    traj_cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
    group_ids: Optional[np.ndarray] = None,
    sinkhorn_reg: float = 0.05,
    device: Optional[torch.device] = None,
) -> Tuple[MCSupervisionBundle, np.ndarray]:
    """Generate R independent MC batches (total budget B=R*M) and compute BOTH Task A (Pooled) and Task B (Replicates).

    Returns (MCSupervisionBundle, pooled_clouds [N, B, T, D]).
    """
    rep_clouds, rep_seeds = sample_independent_mc_replicates(
        oracle, histories, conditions, posteriors, n_reps=n_reps, mc_per_rep=mc_per_rep, base_seed_offset=base_seed_offset
    )
    n_a = int(histories.shape[0])
    dist_reps = np.zeros((int(n_reps), n_a, n_a), dtype=np.float32)
    for r in range(int(n_reps)):
        dist_reps[r] = compute_distance_matrix(
            rep_clouds[r], scales, metric=metric, traj_cfg=traj_cfg, group_ids=group_ids,
            sinkhorn_reg=sinkhorn_reg, device=device, seed=42 + r,
        )

    # Task A: Pool all R batches into [N, R*M, T, D] and compute distance ONCE on full budget B = R*M
    pooled_clouds = np.transpose(rep_clouds, (1, 0, 2, 3, 4)).reshape(n_a, int(n_reps) * int(mc_per_rep), oracle.T, oracle.D)
    dist_pooled = compute_distance_matrix(
        pooled_clouds, scales, metric=metric, traj_cfg=traj_cfg, group_ids=group_ids,
        sinkhorn_reg=sinkhorn_reg, device=device, seed=42,
    )
    dist_ensemble = dist_reps.mean(axis=0).astype(np.float32)

    bundle = MCSupervisionBundle(
        dist_pooled=dist_pooled,
        dist_ensemble=dist_ensemble,
        dist_reps=dist_reps,
        n_reps=int(n_reps),
        mc_per_rep=int(mc_per_rep),
        total_budget=int(n_reps) * int(mc_per_rep),
        metric=metric,
        stream_seeds=rep_seeds,
    )
    return bundle, pooled_clouds
