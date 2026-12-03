"""V2.1 Gate A Tests: MC-A/B/C/D independence, null bias, Sinkhorn agreement, hierarchical bootstrap & multiple testing."""

from __future__ import annotations

import numpy as np

from fdgnet.v2.oracle import HistoryStateOracle, OracleSpec, sample_batch_conditional_futures
from fdgnet.v2_1.metrics import (
    benjamini_hochberg_correction,
    compute_unified_within_c_geometry,
    format_p_value,
    hierarchical_bootstrap_group_metric,
    hierarchical_bootstrap_pooled_spearman,
    holm_correction,
    paired_group_sign_flip_test,
    paired_hierarchical_bootstrap_pooled_spearman,
)
from fdgnet.v2_1.oracle import (
    evaluate_null_same_distribution_w1,
    evaluate_sinkhorn_regularization_convergence,
    get_mc_stream_seed,
)


def test_four_mc_pools_disjoint_and_reproducible() -> None:
    seeds = set()
    for pool in ("MC-A", "MC-B", "MC-C", "MC-D"):
        for base in (42, 102, 202):
            for idx in range(5):
                s = get_mc_stream_seed(pool, base, idx)
                assert s == get_mc_stream_seed(pool, base, idx)
                seeds.add(s)
    assert len(seeds) == 4 * 3 * 5


def test_null_same_distribution_and_variance_shrinkage() -> None:
    oracle = HistoryStateOracle(OracleSpec(mechanism="temporal", dependency_mode="joint"))
    rng = np.random.default_rng(7)
    h = oracle.sample_history(1, 1, rng)[0]
    c = np.array([0.4, 0.0, 0.0, 0.0], dtype=np.float32)
    res = evaluate_null_same_distribution_w1(
        oracle, h, c, scales=np.ones(5), mc_sizes=(16, 64), n_repeats=6, base_seed=42
    )
    # Finite-sample empirical W1 under H0 (P_i = P_j) is strictly positive, decays with M, while CRN == 0
    assert res["16"]["empirical_bias_mean"] > 0.0
    assert res["64"]["empirical_bias_mean"] < res["16"]["empirical_bias_mean"]
    assert res["16"]["crn_diagnostic_mean"] < 1e-6
    assert res["64"]["crn_diagnostic_mean"] < 1e-6


def test_exact_lsa_vs_sinkhorn_convergence() -> None:
    oracle = HistoryStateOracle(OracleSpec(mechanism="temporal", dependency_mode="joint"))
    rng = np.random.default_rng(11)
    h = np.concatenate([oracle.sample_history(k, 4, rng) for k in range(3)], axis=0)
    c = np.zeros((12, 4), dtype=np.float32)
    gids = np.zeros((12,), dtype=np.int64)
    mc = sample_batch_conditional_futures(oracle, h, c, n_mc=32, stream_seed=999)
    sk = evaluate_sinkhorn_regularization_convergence(
        mc, scales=np.ones(5), group_ids=gids, regs=(0.20, 0.05, 0.01)
    )
    # Smaller reg reduces bias vs exact LSA and keeps high rank correlation
    assert sk["sinkhorn_grid"]["0.010"]["mae"] < sk["sinkhorn_grid"]["0.200"]["mae"]
    assert sk["sinkhorn_grid"]["0.050"]["within_c_spearman"] > 0.90


def test_unified_pooled_bootstrap_and_paired_tests() -> None:
    rng = np.random.default_rng(42)
    gids = np.repeat(np.arange(6, dtype=np.int64), 12)
    # Construct 4 synthetic seeds with strong known signal in A and weaker in B
    tables_a, tables_b = [], []
    groups_a, groups_b = [], []
    for s in range(4):
        pts = rng.standard_normal((72, 4))
        from scipy.spatial.distance import cdist

        w1 = cdist(pts, pts)
        emb_a = pts + 0.15 * rng.standard_normal((72, 4))
        emb_b = pts + 1.20 * rng.standard_normal((72, 4))
        ga = compute_unified_within_c_geometry(emb_a, w1, gids)
        gb = compute_unified_within_c_geometry(emb_b, w1, gids)
        tables_a.append(ga["group_pair_tables"])
        tables_b.append(gb["group_pair_tables"])
        groups_a.append(ga["per_group_within_c_spearman"])
        groups_b.append(gb["per_group_within_c_spearman"])

    ci_a = hierarchical_bootstrap_pooled_spearman(tables_a, repetitions=400, seed=1)
    assert ci_a["ci_low"] <= ci_a["point"] <= ci_a["ci_high"]
    assert ci_a["point"] > 0.85

    paired_pool = paired_hierarchical_bootstrap_pooled_spearman(tables_a, tables_b, repetitions=400, seed=2)
    assert paired_pool["diff_point"] > 0.20
    assert paired_pool["ci_low"] > 0.10
    assert paired_pool["p_value"] < 0.05

    sf = paired_group_sign_flip_test(groups_a, groups_b, n_permutations=2000, bootstrap_reps=400, seed=3)
    assert sf["diff_mean"] > 0.20
    assert sf["p_value"] < 0.01
    assert sf["p_value"] > 0.0  # strictly positive

    # Multiple testing & p-value formatter
    holm = holm_correction([0.001, 0.02, 0.04, 0.50])
    bh = benjamini_hochberg_correction([0.001, 0.02, 0.04, 0.50])
    assert holm[0] <= holm[1] <= holm[2] <= holm[3]
    assert bh[0] <= bh[1] <= bh[2] <= bh[3]
    assert format_p_value(0.0001) == "p < 0.001"
    assert format_p_value(0.0) == "p < 0.001"
    assert format_p_value(0.0234) == "p = 0.0234"


def test_bootstrap_null_and_coverage_calibration() -> None:
    rng = np.random.default_rng(123)
    # Null test: 40 trials with zero true difference should rarely trigger p < 0.05
    fps = 0
    for t in range(40):
        sa = [{g: float(rng.normal(0.0, 0.2)) for g in range(8)} for _ in range(5)]
        sb = [{g: float(sa[s][g] + rng.normal(0.0, 0.2)) for g in range(8)} for s in range(5)]
        r = paired_group_sign_flip_test(sa, sb, n_permutations=500, bootstrap_reps=100, seed=t)
        if r["p_value"] < 0.05:
            fps += 1
    assert fps / 40.0 <= 0.18

    # Hierarchical CI sanity
    sv = [{g: float(1.0 + rng.normal(0.0, 0.1)) for g in range(8)} for _ in range(6)]
    ci = hierarchical_bootstrap_group_metric(sv, repetitions=400, seed=9)
    assert 0.85 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1.15

