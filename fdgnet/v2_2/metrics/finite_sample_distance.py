"""Phase 1: Finite-sample distribution distances on R^120 trajectories (Exact W1, Sinkhorn W1, Sliced W1, Energy, MMD).

Strictly distinguishes each distance metric (never equating Sliced W1, Energy Distance, or MMD
numerically with W1, and never labeling entropic Sinkhorn as Exact W1).
Supports GPU acceleration (PyTorch CUDA) for large-M chunked computations.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import torch


def exact_w1_pair(x: np.ndarray, y: np.ndarray, normalize_dim: bool = True) -> float:
    """Exact empirical Wasserstein-1 distance via Linear Sum Assignment on L2 ground cost.

    x, y: [M, D_flat] standardized trajectory clouds.
    Matches V1/V2/V2.1 path ground cost: ||u - v||_2 / sqrt(D_flat) when normalize_dim=True.
    """
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    cost = cdist(x64, y64, metric="euclidean")
    if normalize_dim:
        cost = cost / np.sqrt(float(x64.shape[1]))
    r_ind, c_ind = linear_sum_assignment(cost)
    return float(cost[r_ind, c_ind].mean())


def exact_w1_pairs(
    clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    normalize_dim: bool = True,
    max_workers: int = 8,
) -> np.ndarray:
    """Compute exact LSA W1 across all fixed anchor pairs (pair_i, pair_j) with GIL-free thread pool."""
    pairs = list(zip(pair_i.tolist(), pair_j.tolist()))
    if max_workers <= 1 or len(pairs) < 16:
        return np.array(
            [exact_w1_pair(clouds[i], clouds[j], normalize_dim=normalize_dim) for i, j in pairs],
            dtype=np.float64,
        )

    def _one(ij: Tuple[int, int]) -> float:
        return exact_w1_pair(clouds[ij[0]], clouds[ij[1]], normalize_dim=normalize_dim)

    with ThreadPoolExecutor(max_workers=int(max_workers)) as ex:
        return np.array(list(ex.map(_one, pairs)), dtype=np.float64)


@torch.no_grad()
def sinkhorn_w1_pair_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    reg: float = 0.05,
    n_iters: int = 80,
    normalize_dim: bool = True,
) -> float:
    """Stabilized log-domain entropic Sinkhorn approximation to W1 on GPU/CPU (NOT Exact W1!).

    Returns the primal transport cost <P_reg, C> for the converged entropic plan P_reg.
    """
    cost = torch.cdist(x, y, p=2.0)
    if normalize_dim:
        cost = cost / float(np.sqrt(x.shape[1]))
    m, n = cost.shape
    log_a = torch.full((m,), -float(np.log(m)), device=cost.device, dtype=cost.dtype)
    log_b = torch.full((n,), -float(np.log(n)), device=cost.device, dtype=cost.dtype)
    u = torch.zeros_like(log_a)
    v = torch.zeros_like(log_b)
    inv_reg = 1.0 / float(reg)
    neg_c = -cost * inv_reg
    for _ in range(int(n_iters)):
        u = log_a - torch.logsumexp(neg_c + v[None, :], dim=1)
        v = log_b - torch.logsumexp(neg_c + u[:, None], dim=0)
    log_p = u[:, None] + v[None, :] + neg_c
    p = torch.exp(log_p)
    return float(torch.sum(p * cost).item())


@torch.no_grad()
def sinkhorn_w1_pairs(
    clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    reg: float = 0.05,
    n_iters: int = 80,
    device: Optional[torch.device] = None,
    normalize_dim: bool = True,
) -> np.ndarray:
    """Batched GPU/CPU stabilized log-domain entropic Sinkhorn W1 across anchor pairs (NOT Exact W1)."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    t_clouds = torch.as_tensor(clouds, dtype=torch.float32, device=dev)
    m = clouds.shape[1]
    inv_sqrt_d = 1.0 / float(np.sqrt(clouds.shape[2])) if normalize_dim else 1.0
    inv_reg = 1.0 / float(reg)

    # Choose safe pair batch size based on M^2 memory (24GB RTX 4090 handles these effortlessly)
    if m <= 64:
        batch_pairs = 2048
    elif m <= 128:
        batch_pairs = 512
    elif m <= 256:
        batch_pairs = 276
    elif m <= 512:
        batch_pairs = 96
    elif m <= 1024:
        batch_pairs = 32
    elif m <= 2048:
        batch_pairs = 16
    else:
        batch_pairs = 4

    log_a = torch.full((1, m), -float(np.log(m)), device=dev, dtype=torch.float32)
    pi_t = torch.as_tensor(pair_i, dtype=torch.long, device=dev)
    pj_t = torch.as_tensor(pair_j, dtype=torch.long, device=dev)
    out = np.empty(len(pair_i), dtype=np.float64)

    for s in range(0, len(pair_i), batch_pairs):
        e = min(s + batch_pairs, len(pair_i))
        x = t_clouds[pi_t[s:e]]  # [B, M, D]
        y = t_clouds[pj_t[s:e]]  # [B, M, D]
        cost = torch.cdist(x, y, p=2.0) * inv_sqrt_d  # [B, M, M]
        neg_c = -cost * inv_reg
        u = torch.zeros((e - s, m), device=dev, dtype=torch.float32)
        v = torch.zeros((e - s, m), device=dev, dtype=torch.float32)
        for _ in range(int(n_iters)):
            u = log_a - torch.logsumexp(neg_c + v[:, None, :], dim=2)
            v = log_a - torch.logsumexp(neg_c + u[:, :, None], dim=1)
        p = torch.exp(u[:, :, None] + v[:, None, :] + neg_c)
        out[s:e] = torch.sum(p * cost, dim=(1, 2)).cpu().numpy()
    return out


def make_fixed_unit_projections(dim: int, max_projections: int = 256, seed: int = 12345) -> np.ndarray:
    """Generate fixed unit-norm random projection vectors on S^{dim-1} shared across all M & methods."""
    rng = np.random.default_rng(int(seed))
    dirs = rng.standard_normal((int(max_projections), int(dim))).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    return dirs


@torch.no_grad()
def sliced_w1_pairs(
    clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    projections: np.ndarray,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Fast GPU/CPU Sliced Wasserstein-1 distance SW_1(P_i, P_j) using exact 1D quantile sorting."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    t_clouds = torch.as_tensor(clouds, dtype=torch.float32, device=dev)        # [A, M, D]
    t_proj = torch.as_tensor(projections, dtype=torch.float32, device=dev)     # [L, D]
    # Project: [A, M, L] -> sort along M dimension!
    proj_vals = torch.einsum("amd,ld->aml", t_clouds, t_proj)
    sorted_vals, _ = torch.sort(proj_vals, dim=1)  # [A, M, L]

    out = np.empty(len(pair_i), dtype=np.float64)
    # Vectorize in chunks of pairs to keep VRAM small even for M=16384
    chunk = 64
    pi_t = torch.as_tensor(pair_i, dtype=torch.long, device=dev)
    pj_t = torch.as_tensor(pair_j, dtype=torch.long, device=dev)
    for start in range(0, len(pair_i), chunk):
        end = min(start + chunk, len(pair_i))
        diff = torch.abs(sorted_vals[pi_t[start:end]] - sorted_vals[pj_t[start:end]])
        out[start:end] = diff.mean(dim=(1, 2)).cpu().numpy()
    return out


@torch.no_grad()
def _chunked_mean_l2(
    x: torch.Tensor,
    y: torch.Tensor,
    same_set: bool = False,
    chunk_size: int = 4096,
    inv_sqrt_d: float = 1.0,
) -> float:
    """Memory-safe GPU-accumulated mean Euclidean distance E||X - Y||_2 (single host sync at end)."""
    m, n = x.shape[0], y.shape[0]
    total = torch.zeros((), device=x.device, dtype=torch.float64)
    for i0 in range(0, m, chunk_size):
        i1 = min(i0 + chunk_size, m)
        xi = x[i0:i1]
        for j0 in range(0, n, chunk_size):
            j1 = min(j0 + chunk_size, n)
            yj = y[j0:j1]
            d = torch.cdist(xi, yj, p=2.0) * inv_sqrt_d
            total += d.sum(dtype=torch.float64)
    val = float(total.item())
    if same_set:
        return val / max(float(m * (m - 1)), 1.0)
    return val / max(float(m * n), 1.0)


@torch.no_grad()
def energy_distance_pairs(
    clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    device: Optional[torch.device] = None,
    normalize_dim: bool = True,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Unbiased U-statistic Energy Distance sqrt(max(2 E||X-Y|| - E||X-X'|| - E||Y-Y'||, 0))."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    t_clouds = torch.as_tensor(clouds, dtype=torch.float32, device=dev)
    inv_sqrt_d = 1.0 / float(np.sqrt(clouds.shape[2])) if normalize_dim else 1.0
    n_anchors = clouds.shape[0]

    # Precompute within-cloud unbiased mean distance once per anchor
    within = np.empty(n_anchors, dtype=np.float64)
    for a in range(n_anchors):
        within[a] = _chunked_mean_l2(t_clouds[a], t_clouds[a], same_set=True, chunk_size=chunk_size, inv_sqrt_d=inv_sqrt_d)

    out = np.empty(len(pair_i), dtype=np.float64)
    for idx, (i, j) in enumerate(zip(pair_i, pair_j)):
        ii, jj = int(i), int(j)
        cross = _chunked_mean_l2(t_clouds[ii], t_clouds[jj], same_set=False, chunk_size=chunk_size, inv_sqrt_d=inv_sqrt_d)
        ed2 = 2.0 * cross - within[ii] - within[jj]
        out[idx] = float(np.sqrt(max(ed2, 0.0)))
    return out


@torch.no_grad()
def estimate_median_bandwidth(clouds: np.ndarray, max_points: int = 512, seed: int = 42, normalize_dim: bool = True) -> float:
    """Estimate median pairwise Euclidean distance across anchor clouds as canonical RBF bandwidth reference."""
    rng = np.random.default_rng(int(seed))
    flat = clouds.reshape(-1, clouds.shape[-1])
    if flat.shape[0] > max_points:
        idx = rng.choice(flat.shape[0], size=max_points, replace=False)
        flat = flat[idx]
    d = cdist(flat.astype(np.float64), flat.astype(np.float64), metric="euclidean")
    if normalize_dim:
        d = d / np.sqrt(float(flat.shape[1]))
    tri = d[np.triu_indices(d.shape[0], k=1)]
    return float(max(np.median(tri), 1e-4))


@torch.no_grad()
def _chunked_mean_rbf(
    x: torch.Tensor,
    y: torch.Tensor,
    gamma: float,
    same_set: bool = False,
    chunk_size: int = 4096,
    inv_d: float = 1.0,
) -> float:
    """Memory-safe GPU-accumulated unbiased mean RBF kernel exp(-gamma * ||x-y||^2 * inv_d)."""
    m, n = x.shape[0], y.shape[0]
    total = torch.zeros((), device=x.device, dtype=torch.float64)
    for i0 in range(0, m, chunk_size):
        i1 = min(i0 + chunk_size, m)
        xi = x[i0:i1]
        for j0 in range(0, n, chunk_size):
            j1 = min(j0 + chunk_size, n)
            yj = y[j0:j1]
            sq = torch.cdist(xi, yj, p=2.0).pow(2) * inv_d
            k = torch.exp(-gamma * sq)
            total += k.sum(dtype=torch.float64)
    val = float(total.item())
    if same_set:
        return (val - float(m)) / max(float(m * (m - 1)), 1.0)
    return val / max(float(m * n), 1.0)


@torch.no_grad()
def rbf_mmd_pairs(
    clouds: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    bandwidth: float,
    device: Optional[torch.device] = None,
    normalize_dim: bool = True,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Unbiased U-statistic RBF-MMD sqrt(max(E[k(X,X')] + E[k(Y,Y')] - 2 E[k(X,Y)], 0))."""
    dev = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    t_clouds = torch.as_tensor(clouds, dtype=torch.float32, device=dev)
    inv_d = 1.0 / float(clouds.shape[2]) if normalize_dim else 1.0
    gamma = 1.0 / (2.0 * max(float(bandwidth), 1e-6) ** 2)
    n_anchors = clouds.shape[0]

    within = np.empty(n_anchors, dtype=np.float64)
    for a in range(n_anchors):
        within[a] = _chunked_mean_rbf(
            t_clouds[a], t_clouds[a], gamma=gamma, same_set=True, chunk_size=chunk_size, inv_d=inv_d
        )

    out = np.empty(len(pair_i), dtype=np.float64)
    for idx, (i, j) in enumerate(zip(pair_i, pair_j)):
        ii, jj = int(i), int(j)
        cross = _chunked_mean_rbf(
            t_clouds[ii], t_clouds[jj], gamma=gamma, same_set=False, chunk_size=chunk_size, inv_d=inv_d
        )
        mmd2 = within[ii] + within[jj] - 2.0 * cross
        out[idx] = float(np.sqrt(max(mmd2, 0.0)))
    return out
