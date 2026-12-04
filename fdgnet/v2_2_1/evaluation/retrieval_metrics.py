"""Phase E: Conditional distribution retrieval evaluation with explicit marginal-vs-joint coverage distinction."""

from __future__ import annotations

from typing import Dict

import numpy as np

from fdgnet.v2_2.retrieval.probabilistic_evaluation import (
    compute_conditional_distribution_metrics,
    compute_probabilistic_forecast_scores,
)


def compute_topk_retrieval_accuracy(
    retrieved_indices: np.ndarray,
    oracle_cross_dist: np.ndarray,
    k: int,
) -> float:
    """Fraction of retrieved Top-K training neighbors overlapping with the Oracle Reference Top-K neighbors."""
    nq = retrieved_indices.shape[0]
    k_eff = min(int(k), retrieved_indices.shape[1], oracle_cross_dist.shape[1])
    accs = []
    for q in range(nq):
        ora_top = set(np.argsort(oracle_cross_dist[q])[:k_eff].tolist())
        ret_top = set(retrieved_indices[q, :k_eff].tolist())
        accs.append(len(ora_top.intersection(ret_top)) / float(k_eff))
    return float(np.mean(accs))


def evaluate_retrieval_predictions(
    retrieved_futures: np.ndarray,
    weights: np.ndarray,
    oracle_eval_futures: np.ndarray,
    observed_futures: np.ndarray,
    scales: np.ndarray,
    retrieved_indices: np.ndarray | None = None,
    oracle_cross_dist: np.ndarray | None = None,
    n_projections: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    """Full Phase E retrieval evaluation reusing V2.2 proper scoring primitives.

    Explicitly names `coordinate_marginal_coverage_80/90` to distinguish coordinate-wise marginal coverage
    from full multivariate trajectory joint coverage (Section 6.2).
    """
    dm = compute_conditional_distribution_metrics(
        retrieved_futures, weights, oracle_eval_futures, scales, n_projections=n_projections, seed=seed
    )
    pm = compute_probabilistic_forecast_scores(retrieved_futures, weights, observed_futures, scales)
    out = {
        "conditional_w1": dm["conditional_w1"],
        "conditional_sliced_w1": dm["conditional_sliced_w1"],
        "conditional_energy_distance": dm["conditional_energy_distance"],
        "energy_score": pm["energy_score"],
        "variogram_score": pm["variogram_score"],
        "crps": pm["crps"],
        "coordinate_marginal_coverage_80": pm["coverage_80"],
        "coordinate_marginal_width_80": pm["width_80"],
        "coordinate_cal_error_80": pm["cal_error_80"],
        "coordinate_marginal_coverage_90": pm["coverage_90"],
        "coordinate_marginal_width_90": pm["width_90"],
        "coordinate_cal_error_90": pm["cal_error_90"],
    }
    if retrieved_indices is not None and oracle_cross_dist is not None:
        out["topk_retrieval_accuracy"] = compute_topk_retrieval_accuracy(
            retrieved_indices, oracle_cross_dist, k=retrieved_indices.shape[1]
        )
    return out
