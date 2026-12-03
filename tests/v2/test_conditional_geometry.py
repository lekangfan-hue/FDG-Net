"""V2 Test 6: Conditional geometry metrics, degeneracy detection, tie-aware P@K, and cluster bootstrap."""

from __future__ import annotations

import numpy as np

from fdgnet.v2.metrics import (
    cluster_bootstrap_ci,
    compute_global_spearman,
    compute_within_condition_local_w1,
    compute_within_condition_precision_at_k,
    compute_within_condition_spearman,
    paired_cluster_bootstrap,
)


def test_within_condition_spearman_and_degeneracy() -> None:
    rng = np.random.default_rng(42)
    gids = np.repeat(np.arange(4, dtype=np.int64), 12)
    pts = rng.standard_normal((48, 6))
    # True Oracle = Euclidean dist of pts
    from scipy.spatial.distance import cdist

    w1 = cdist(pts, pts)
    # Perfect embedding -> Spearman = 1.0
    g_res = compute_global_spearman(pts, w1)
    wc_res = compute_within_condition_spearman(pts, w1, gids)
    assert np.isclose(g_res["global_spearman"], 1.0, atol=1e-6)
    assert np.isclose(wc_res["within_c_spearman"], 1.0, atol=1e-6)
    assert not wc_res["within_c_degenerate"]

    # Constant embedding within each group (like Condition-only input) -> NaN + degenerate=True
    const_emb = np.zeros((48, 6))
    for g in range(4):
        const_emb[gids == g, 0] = float(g)
    wc_deg = compute_within_condition_spearman(const_emb, w1, gids)
    assert wc_deg["within_c_degenerate"]
    assert np.isnan(wc_deg["within_c_spearman"])

    # Tie-aware Precision@K on constant within-group embedding equals exact chance rate K/11
    pk_const = compute_within_condition_precision_at_k(const_emb, w1, gids, k_values=(1, 3, 5))
    assert np.isclose(pk_const["within_c_precision@1"], 1.0 / 11.0, atol=1e-6)
    assert np.isclose(pk_const["within_c_precision@3"], 3.0 / 11.0, atol=1e-6)
    assert np.isclose(pk_const["within_c_precision@5"], 5.0 / 11.0, atol=1e-6)

    # Constant Oracle within group (Condition-only data mode) -> NaN + degenerate=True
    w1_const_within = np.abs(gids[:, None] - gids[None, :]).astype(np.float64)
    wc_oracle_deg = compute_within_condition_spearman(pts, w1_const_within, gids)
    assert wc_oracle_deg["within_c_degenerate"]
    assert np.isnan(wc_oracle_deg["within_c_spearman"])
    pk_deg = compute_within_condition_precision_at_k(pts, w1_const_within, gids, k_values=(1, 3, 5))
    assert pk_deg["within_c_precision@3_degenerate"]
    assert np.isnan(pk_deg["within_c_precision@3"])


def test_grouped_local_w1_and_cluster_bootstrap() -> None:
    rng = np.random.default_rng(7)
    gids = np.repeat(np.arange(3, dtype=np.int64), 12)
    pts = rng.standard_normal((36, 4))
    from scipy.spatial.distance import cdist

    w1 = cdist(pts, pts)
    mc_b = rng.standard_normal((36, 16, 12, 5)).astype(np.float32)

    lw1 = compute_within_condition_local_w1(
        embeddings=pts,
        oracle_w1=w1,
        mc_futures_eval=mc_b,
        group_ids=gids,
        scales=np.ones(5),
        k_values=(3, 5),
    )
    assert np.isclose(lw1["within_c_local_w1@3"], lw1["oracle_within_c_local_w1@3"], atol=1e-6)
    assert len(lw1["within_c_local_w1@3_per_group"]) == 3

    a = {0: 0.80, 1: 0.85, 2: 0.82, 3: 0.78, 4: 0.84, 5: 0.81}
    b = {0: 0.40, 1: 0.45, 2: 0.42, 3: 0.38, 4: 0.44, 5: 0.41}
    ci = cluster_bootstrap_ci(a, repetitions=500)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    paired = paired_cluster_bootstrap(a, b, repetitions=500)
    assert np.isclose(paired["diff_mean"], 0.40, atol=1e-6)
    assert paired["ci_low"] > 0.35
    assert paired["p_value_two_sided"] < 0.01
