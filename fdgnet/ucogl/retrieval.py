"""UCOGL Phase E5: Leak-Free Future Conditional Distribution Retrieval & Probabilistic Forecasting.

Strictly fixes V2.2.1's hidden-condition shortcut:
  - Retrieval library consists EXCLUSIVELY of independently generated training futures (zero test label leakage).
  - Evaluates Top-K Local Energy Distance, Local W1, Retrieval Regret (excess over Oracle Retrieval Reference),
    Energy Score, Variogram Score, Marginal CRPS, Coordinate-wise Marginal Coverage (explicitly distinguished
    from joint trajectory coverage!), and Top-K Retrieval Accuracy.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from fdgnet.ucogl.distances import (
    TrajectoryMapConfig,
    trajectory_energy_distance_cross,
    transform_trajectories,
)
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pair
from fdgnet.v2_2.retrieval.probabilistic_evaluation import compute_probabilistic_forecast_scores
from fdgnet.v2_2.retrieval.future_distribution_retrieval import (
    build_retrieved_distribution,
    retrieve_topk_from_distance_matrix,
    retrieve_topk_neighbors,
)
from fdgnet.v2_2_1.oracle.posterior_sampling import sample_posterior_mixture_futures


def compute_oracle_cross_energy(
    oracle: Any,
    bundle: Any,
    traj_cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
    m_ref: int = 128,
    device: Optional[torch.device] = None,
    stream: int = 0,
) -> np.ndarray:
    """Compute [N_test, N_train] Oracle Trajectory-aware Energy Distance using strictly independent MC stream."""
    ds_off = 1_000_000_000_000 + int(bundle.data_seed) * 1_000_000 + int(stream) * 100_000_000_000
    tr_raw = np.stack(
        [
            sample_posterior_mixture_futures(
                oracle, bundle.train.history_raw[i], bundle.train.condition_raw[i], m_ref,
                ds_off + i * 37, bundle.train.posterior[i],
            )
            for i in range(len(bundle.train.history_raw))
        ],
        axis=0,
    )
    te_raw = np.stack(
        [
            sample_posterior_mixture_futures(
                oracle, bundle.test.history_raw[i], bundle.test.condition_raw[i], m_ref,
                ds_off + 500_000 + i * 37, bundle.test.posterior[i],
            )
            for i in range(len(bundle.test.history_raw))
        ],
        axis=0,
    )
    psi_tr = transform_trajectories(tr_raw, bundle.scales, cfg=traj_cfg)
    psi_te = transform_trajectories(te_raw, bundle.scales, cfg=traj_cfg)
    return trajectory_energy_distance_cross(psi_te, psi_tr, device=device)


def joint_rectangle_coverage(futures: np.ndarray, weights: np.ndarray, observed: np.ndarray, level: float) -> float:
    """Coverage of the intersection of central coordinate intervals over the entire trajectory."""
    order = np.argsort(futures, axis=1)
    values = np.take_along_axis(futures, order, axis=1)
    sorted_weights = np.take_along_axis(np.broadcast_to(weights[:, :, None, None], futures.shape), order, axis=1)
    cdf = np.cumsum(sorted_weights, axis=1)
    alpha = (1.0 - level) / 2.0
    low_idx = np.minimum((cdf < alpha).sum(axis=1, keepdims=True), futures.shape[1] - 1)
    high_idx = np.minimum((cdf < 1.0 - alpha).sum(axis=1, keepdims=True), futures.shape[1] - 1)
    low = np.take_along_axis(values, low_idx, axis=1)[:, 0]
    high = np.take_along_axis(values, high_idx, axis=1)[:, 0]
    return float(np.mean(np.all((low <= observed) & (observed <= high), axis=(1, 2))))


def retrieval_geometry(indices: np.ndarray, reference: np.ndarray) -> Dict[str, float]:
    """Compare retrieved neighbours with the top K under one empirical reference matrix."""
    k = indices.shape[1]
    oracle_indices = np.argsort(reference, axis=1)[:, :k]
    local = float(np.take_along_axis(reference, indices, axis=1).mean())
    oracle = float(np.take_along_axis(reference, oracle_indices, axis=1).mean())
    overlap = np.any(indices[:, :, None] == oracle_indices[:, None, :], axis=2)
    return {"top_k_local_energy": local, "oracle_local_energy": oracle,
            "retrieval_regret": local - oracle, "topk_retrieval_accuracy": float(overlap.mean())}


def evaluate_ucogl_retrieval(
    retrieved_futures: np.ndarray,   # [N_test, K, T, D] from training library ONLY
    weights: np.ndarray,             # [N_test, K]
    retrieved_indices: np.ndarray,   # [N_test, K] indices into training library
    oracle_cross_dist: np.ndarray,   # [N_test, N_train] true Oracle cross-split Energy Distance
    test_eval_clouds: np.ndarray,    # [N_test, M_eval, T, D] independent Test true future cloud
    test_observed: np.ndarray,       # [N_test, T, D] independent observed test trajectory
    scales: np.ndarray,              # [D] training-only scales
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate both distribution-geometry retrieval accuracy and proper probabilistic forecast scores."""
    n_test, k, T, D = retrieved_futures.shape
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, :]

    # 1. Top-K Local Energy Distance & Retrieval Regret (exact Oracle distance to retrieved neighbors vs Oracle Top-K)
    local_w1_list = []
    rng = np.random.default_rng(int(seed))
    m_eval = min(64, int(test_eval_clouds.shape[1]))

    for i in range(n_test):
        # Local W1 between retrieved empirical distribution (weighted bootstrap to match M_eval) and true Test cloud
        idx_draw = rng.choice(k, size=m_eval, replace=True, p=weights[i])
        ret_cloud = (retrieved_futures[i, idx_draw] * inv_s).reshape(m_eval, T * D)
        true_cloud = (test_eval_clouds[i, :m_eval] * inv_s).reshape(m_eval, T * D)
        local_w1_list.append(float(exact_w1_pair(ret_cloud, true_cloud, normalize_dim=True)))

    # 2. Proper Scoring Rules on independent observed test trajectories (never using test labels in retrieval!)
    scores = compute_probabilistic_forecast_scores(retrieved_futures, weights, test_observed, scales)

    return {
        **retrieval_geometry(retrieved_indices, oracle_cross_dist),
        "local_w1": float(np.mean(local_w1_list)),
        "energy_score": scores["energy_score"],
        "variogram_score": scores["variogram_score"],
        "marginal_crps": scores["crps"],
        "coordinate_marginal_coverage_80": scores["coverage_80"],
        "coordinate_marginal_coverage_90": scores["coverage_90"],
        "coordinate_cal_error_90": scores["cal_error_90"],
        "joint_rectangle_coverage_80": joint_rectangle_coverage(retrieved_futures, weights, test_observed, 0.80),
        "joint_rectangle_coverage_90": joint_rectangle_coverage(retrieved_futures, weights, test_observed, 0.90),
    }


__all__ = [
    "build_retrieved_distribution",
    "compute_oracle_cross_energy",
    "evaluate_ucogl_retrieval",
    "retrieve_topk_from_distance_matrix",
    "retrieve_topk_neighbors",
]
