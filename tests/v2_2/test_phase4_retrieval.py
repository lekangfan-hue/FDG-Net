"""Phase 4 unit tests: Temporal gap leakage guard, Top-K retrieval weighting, proper scoring metrics."""

from __future__ import annotations

import numpy as np
import pytest

from fdgnet.v2_2.retrieval.future_distribution_retrieval import (
    build_retrieved_distribution,
    enforce_temporal_split_gap,
    retrieve_topk_neighbors,
)
from fdgnet.v2_2.retrieval.probabilistic_evaluation import (
    compute_conditional_distribution_metrics,
    compute_probabilistic_forecast_scores,
)


def test_temporal_split_gap_blocks_leakage() -> None:
    enforce_temporal_split_gap(train_end_idx=100, test_start_idx=172, history_length=48, prediction_length=24)
    with pytest.raises(ValueError):
        enforce_temporal_split_gap(train_end_idx=100, test_start_idx=150, history_length=48, prediction_length=24)


def test_retrieval_and_proper_probabilistic_scores() -> None:
    rng = np.random.default_rng(42)
    lib_emb = rng.standard_normal((40, 8)).astype(np.float32)
    q_emb = lib_emb[:6] + 0.05 * rng.standard_normal((6, 8)).astype(np.float32)
    lib_fut = rng.standard_normal((40, 24, 5)).astype(np.float32)
    obs_fut = lib_fut[:6].copy()
    oracle_mc = obs_fut[:, None, :, :] + 0.2 * rng.standard_normal((6, 16, 24, 5)).astype(np.float32)
    scales = np.ones(5, dtype=np.float32)

    for wmode in ("uniform", "distance"):
        idx, w = retrieve_topk_neighbors(q_emb, lib_emb, k=5, weighting=wmode)
        assert idx.shape == (6, 5)
        assert np.allclose(w.sum(axis=1), 1.0)
        ret_f, ret_w = build_retrieved_distribution(idx, w, lib_fut)
        dm = compute_conditional_distribution_metrics(ret_f, ret_w, oracle_mc, scales, n_projections=16, seed=42)
        pm = compute_probabilistic_forecast_scores(ret_f, ret_w, obs_fut, scales)
        assert all(np.isfinite(v) for v in dm.values())
        assert all(np.isfinite(v) for v in pm.values())
        assert 0.0 <= pm["coverage_90"] <= 1.0
