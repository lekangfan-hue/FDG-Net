"""Phase 1 unit tests: Independent MC streams, 4 distance metrics, Sinkhorn sensitivity, analytical bimodal matching."""

from __future__ import annotations

import numpy as np
import torch

from fdgnet.v2_2.metrics.distance_uncertainty import (
    compute_m90_threshold,
    pairwise_ordering_accuracy,
    top_k_overlap_and_jaccard,
)
from fdgnet.v2_2.metrics.finite_sample_distance import (
    energy_distance_pairs,
    estimate_median_bandwidth,
    exact_w1_pair,
    exact_w1_pairs,
    make_fixed_unit_projections,
    rbf_mmd_pairs,
    sinkhorn_w1_pairs,
    sliced_w1_pairs,
)
from fdgnet.v2_2.oracle.finite_sample_oracle import (
    build_fixed_anchor_bank,
    build_v22_oracle,
    sample_anchor_mc_futures,
)
from fdgnet.v2_2.oracle.moment_matched_bimodal import (
    build_moment_matched_bimodal_oracle,
    verify_analytical_moment_matching,
)


def test_independent_mc_streams_do_not_overlap() -> None:
    oracle = build_v22_oracle("gaussian_temporal")
    bank = build_fixed_anchor_bank("gaussian_temporal", n_per_state=2, seed=42)
    ca = sample_anchor_mc_futures(oracle, bank, n_mc=16, pool_name="MC-A", rep_index=0, base_seed=42)
    cb = sample_anchor_mc_futures(oracle, bank, n_mc=16, pool_name="MC-B", rep_index=0, base_seed=42)
    cc = sample_anchor_mc_futures(oracle, bank, n_mc=16, pool_name="MC-C", rep_index=0, base_seed=42)
    assert not np.allclose(ca, cb)
    assert not np.allclose(ca, cc)
    assert not np.allclose(cb, cc)


def test_analytical_moment_matched_bimodal_exact_first_second_moments() -> None:
    oracle = build_moment_matched_bimodal_oracle(dependency_mode="joint")
    res = verify_analytical_moment_matching(oracle)
    for k in range(3):
        st = res["per_state"][f"state_{k}"]
        assert st["analytical_max_abs_mean"] < 1e-12
        assert st["analytical_cov_rel_fro_err"] < 1e-12
        assert st["is_psd"] is True
        assert st["cond_cov_min_eig"] > 1e-5


def test_all_four_distance_metrics_zero_self_and_positive_shifted() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((32, 20)).astype(np.float32)
    y_same = x.copy()
    y_shift = (x + 2.0).astype(np.float32)
    clouds = np.stack([x, y_same, y_shift], axis=0)
    pi = np.array([0, 0], dtype=np.int64)
    pj = np.array([1, 2], dtype=np.int64)
    projs = make_fixed_unit_projections(20, max_projections=64, seed=42)
    dev = torch.device("cpu")

    w1 = exact_w1_pairs(clouds, pi, pj, max_workers=1)
    assert np.isclose(w1[0], 0.0, atol=1e-6)
    assert w1[1] > 1.5

    sk_lo = sinkhorn_w1_pairs(clouds, pi, pj, reg=0.05, n_iters=60, device=dev)
    sk_hi = sinkhorn_w1_pairs(clouds, pi, pj, reg=0.50, n_iters=60, device=dev)
    assert sk_lo[1] > 1.5
    # Higher entropic regularization has larger bias relative to exact LSA
    assert abs(sk_hi[1] - w1[1]) >= abs(sk_lo[1] - w1[1]) - 1e-4

    sw1 = sliced_w1_pairs(clouds, pi, pj, projs, device=dev)
    assert np.isclose(sw1[0], 0.0, atol=1e-6)
    assert sw1[1] > 0.3

    ed = energy_distance_pairs(clouds, pi, pj, device=dev)
    assert np.isclose(ed[0], 0.0, atol=1e-5)
    assert ed[1] > 1.0

    bw = estimate_median_bandwidth(clouds, max_points=64)
    mmd = rbf_mmd_pairs(clouds, pi, pj, bandwidth=bw, device=dev)
    assert np.isclose(mmd[0], 0.0, atol=1e-5)
    assert mmd[1] > 0.3


def test_m90_and_ranking_metrics() -> None:
    assert compute_m90_threshold([32, 64, 128, 256], [0.85, 0.91, 0.89, 0.95]) is None
    assert compute_m90_threshold([32, 64, 128, 256], [0.85, 0.91, 0.94, 0.96]) == 64
    est = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ref = np.array([1.1, 2.2, 3.3, 4.4, 5.5, 6.6])
    assert np.isclose(pairwise_ordering_accuracy(est, ref), 1.0)
    pi, pj = np.triu_indices(4, k=1)
    ov, jac = top_k_overlap_and_jaccard(est, ref, n_anchors=4, pair_i=pi, pair_j=pj, k=2)
    assert np.isclose(ov, 1.0) and np.isclose(jac, 1.0)
