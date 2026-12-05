"""Comprehensive unit, numerical-stability, boundary-condition, and legacy-immutability tests for fdgnet.ucogl."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from fdgnet.ucogl.distances import (
    TrajectoryMapConfig,
    compute_distance_matrix,
    trajectory_energy_distance_pairs,
    transform_trajectories,
)
from fdgnet.ucogl.losses import UCOGL_METHODS, UCOGLObjective
from fdgnet.ucogl.mc_supervision import (
    compute_pooled_and_replicate_distances,
    estimate_triplet_reliability,
    hoeffding_lower_bound,
)
from fdgnet.ucogl.oracle import build_ucogl_oracle, generate_grouped_anchors, validate_oracle_reference
from fdgnet.ucogl.retrieval import evaluate_ucogl_retrieval, joint_rectangle_coverage, retrieval_geometry
from fdgnet.ucogl.statistics import hierarchical_paired_comparison, holm_adjust
from fdgnet.ucogl.trainer import build_ucogl_dataset_bundle, train_and_eval_ucogl
from fdgnet.utils.config import PROJECT_ROOT


def test_01_trajectory_energy_metric_properties_and_stability() -> None:
    """Verify alpha_0 > 0 validation, exact zero self-distance, symmetry, triangle inequality, and shift sensitivity."""
    with pytest.raises(ValueError):
        TrajectoryMapConfig(alphas=(0.0, 0.5))
    with pytest.raises(ValueError):
        TrajectoryMapConfig(alphas=(1.0, -0.1))

    rng = np.random.default_rng(7)
    n, m, T, D = 5, 32, 12, 3
    clouds = rng.normal(0.0, 1.0, size=(n, m, T, D)).astype(np.float32)
    clouds[1] = clouds[0].copy()  # Exact duplicate cloud -> distance must be 0
    clouds[2] = clouds[0] + 1.5   # Level shift -> strictly positive distance
    scales = np.ones(D, dtype=np.float32)

    mat = compute_distance_matrix(clouds, scales, metric="trajectory_energy", device=torch.device("cpu"))
    assert mat.shape == (n, n)
    assert np.allclose(mat, mat.T, atol=1e-6), "Distance matrix must be symmetric"
    assert np.allclose(np.diag(mat), 0.0, atol=1e-6), "Diagonal must be zero"
    assert mat[0, 1] < 1e-5, f"Identical empirical clouds must have zero Energy Distance, got {mat[0, 1]}"
    assert mat[0, 2] > 0.1, "Shifted distributions must have strictly positive Energy Distance"
    # Verify metric triangle inequality across all triples
    for i in range(n):
        for j in range(n):
            for k in range(n):
                assert mat[i, k] <= mat[i, j] + mat[j, k] + 1e-4

    # Verify temporal difference term distinguishes same-marginal different-temporal-order trajectories
    t_ax = np.linspace(0, 4 * np.pi, T, dtype=np.float32)
    smooth = np.sin(t_ax)[None, :, None] + 0.05 * rng.normal(size=(m, T, D)).astype(np.float32)
    jagged = np.sin(t_ax * 3.0)[None, :, None] + 0.05 * rng.normal(size=(m, T, D)).astype(np.float32)
    psi_pair = transform_trajectories(np.stack([smooth, jagged], axis=0), scales)
    d_temp = trajectory_energy_distance_pairs(psi_pair, np.array([0]), np.array([1]), device=torch.device("cpu"))
    assert float(d_temp[0]) > 0.05


def test_02_mc_supervision_independence_and_hoeffding_boundaries() -> None:
    """Verify R=1 raises ValueError for reliability, Hoeffding monotonicity, and Pooled != Ensemble."""
    with pytest.raises(ValueError):
        hoeffding_lower_bound(torch.tensor([0.9]), n_reps=1, delta=0.10)

    r_reps = torch.zeros((16, 4, 4), dtype=torch.float32)
    # Construct deterministic ordering: d(0,1)=0.2 < d(0,2)=0.8 in ALL 16 reps -> p_hat=1.0, q_hat=1.0
    r_reps[:, 0, 1] = 0.2
    r_reps[:, 0, 2] = 0.8
    # Ties / 50-50 split: d(0,3)=0.5 vs d(0,1)=0.2 half the time, flipped half the time
    r_reps[:8, 1, 2] = 0.3
    r_reps[:8, 1, 3] = 0.7
    r_reps[8:, 1, 2] = 0.7
    r_reps[8:, 1, 3] = 0.3

    rel = estimate_triplet_reliability(
        r_reps,
        i=torch.tensor([0, 1]),
        j=torch.tensor([1, 2]),
        k=torch.tensor([2, 3]),
        delta=0.10,
        gamma=1.0,
    )
    assert float(rel["p_hat"][0]) == pytest.approx(1.0)
    assert float(rel["q_hat"][0]) == pytest.approx(1.0)
    expected_q_l = max(0.5, 1.0 - float(np.sqrt(np.log(2.0 / 0.10) / 32.0)))
    assert float(rel["q_lower"][0]) == pytest.approx(expected_q_l, abs=1e-5)
    assert float(rel["w_ucogl"][0]) == pytest.approx(2.0 * expected_q_l - 1.0, abs=1e-5)
    # 50-50 noisy triplet -> q_hat=0.5 -> q_lower=0.5 -> weight=0.0
    assert float(rel["p_hat"][1]) == pytest.approx(0.5)
    assert float(rel["q_lower"][1]) == pytest.approx(0.5)
    assert float(rel["w_ucogl"][1]) == pytest.approx(0.0)

    # Verify Task A Pooled != Ensemble on real Oracle samples
    oracle = build_ucogl_oracle("gaussian_var", task_mode="condition_aware", history_length=24, prediction_length=12)
    anc = generate_grouped_anchors(oracle, n_groups=2, anchors_per_group=4, seed=17, task_mode="condition_aware")
    scales = np.ones(oracle.D, dtype=np.float32)
    mcb, _ = compute_pooled_and_replicate_distances(
        oracle, anc["history_raw"], anc["condition_raw"], anc["posterior"], scales,
        n_reps=4, mc_per_rep=16, base_seed_offset=12345, metric="trajectory_energy", device=torch.device("cpu"),
    )
    assert mcb.total_budget == 64
    assert not np.allclose(mcb.dist_reps[0], mcb.dist_reps[1]), "Independent replicates must not be identical"
    assert not np.allclose(mcb.dist_pooled, mcb.dist_ensemble), "Pooled distance must not be naive ensemble mean"


def test_03_all_eight_methods_gradients_and_zero_weight_safety() -> None:
    """Verify all 8 orthogonal losses compute finite losses & non-zero gradients, plus zero-weight edge safety."""
    bsz, dim, r_cnt = 16, 32, 16
    rng = torch.Generator().manual_seed(99)
    gids = torch.tensor([0] * 8 + [1] * 8, dtype=torch.long)
    base_d = torch.rand((bsz, bsz), generator=rng)
    base_d = 0.5 * (base_d + base_d.T)
    base_d.fill_diagonal_(0.0)
    reps = torch.clamp(base_d[None, :, :] + 0.03 * torch.randn((r_cnt, bsz, bsz), generator=rng), min=0.0)
    descs = {
        "location": torch.randn((bsz, 4), generator=rng),
        "temporal": torch.randn((bsz, 4), generator=rng),
        "coupling": torch.randn((bsz, 4), generator=rng),
        "tail_mode": torch.randn((bsz, 4), generator=rng),
    }

    for meth in (*UCOGL_METHODS, "A1_repeat_hard_bce"):
        emb = torch.randn((bsz, dim), generator=rng, requires_grad=True)
        toks = {k: torch.randn_like(v, requires_grad=True) for k, v in descs.items()}
        obj = UCOGLObjective(method=meth, tau_temp=0.15, gamma=1.0, delta=0.10, triplets_per_batch=64)
        out = obj({"embedding": emb, "descriptors": toks}, descs, base_d, gids, dist_reps_batch=reps)
        loss = out["total_loss"]
        assert torch.isfinite(loss), f"Non-finite loss in {meth}"
        loss.backward()
        assert emb.grad is not None and torch.isfinite(emb.grad).all()
        assert float(emb.grad.abs().sum()) > 0.0, f"Zero gradient in {meth}"

    # Boundary condition: all ties -> w_sum == 0 must NOT produce NaN
    tie_reps = torch.ones((r_cnt, bsz, bsz))
    emb2 = torch.randn((bsz, dim), requires_grad=True)
    toks2 = {k: torch.randn_like(v, requires_grad=True) for k, v in descs.items()}
    obj_u = UCOGLObjective(method="UCOGL", tau_temp=0.15, gamma=1.0, delta=0.10)
    out2 = obj_u({"embedding": emb2, "descriptors": toks2}, descs, torch.ones((bsz, bsz)), gids, dist_reps_batch=tie_reps)
    assert torch.isfinite(out2["total_loss"]) and out2["active_fraction"] == 0.0


def test_04_oracle_final_budget_gate_and_task_mode_isolation() -> None:
    """Verify history_only produces identically zero conditions & final-budget convergence gate never latches."""
    o_hist = build_ucogl_oracle("gaussian_var", task_mode="history_only", history_length=24, prediction_length=12)
    anc_h = generate_grouped_anchors(o_hist, n_groups=2, anchors_per_group=4, seed=5, task_mode="history_only")
    assert np.all(anc_h["condition_raw"] == 0.0), "history_only must have zero condition vector everywhere"

    o_cond = build_ucogl_oracle("gaussian_var", task_mode="condition_aware", history_length=24, prediction_length=12)
    anc_c = generate_grouped_anchors(o_cond, n_groups=2, anchors_per_group=4, seed=5, task_mode="condition_aware")
    assert not np.all(anc_c["condition_raw"] == 0.0)
    # Impossible threshold (0.999999) must force REFERENCE_UNRESOLVED
    res_unres = validate_oracle_reference(
        o_cond, "gaussian_var", "condition_aware", anc_c["history_raw"], anc_c["condition_raw"], anc_c["posterior"],
        scales=np.ones(o_cond.D, dtype=np.float32), metric="trajectory_energy", m_ref_levels=(32, 64),
        convergence_spearman_min=0.999999, convergence_rel_err_max=1e-9, device=torch.device("cpu"),
    )
    assert res_unres.status == "REFERENCE_UNRESOLVED"


def test_05_hierarchical_statistics_and_holm_correction() -> None:
    """Verify hierarchical inference clusters strictly by data_seed (n_data_clusters == 5, not 25)."""
    rows_a, rows_b = [], []
    rng = np.random.default_rng(12)
    for ds in range(5):
        shift = 0.08 + 0.01 * ds
        for ts in range(5):
            base = float(rng.normal(0.5, 0.02))
            rows_b.append({"data_seed": ds, "train_seed": ts, "score": base})
            rows_a.append({"data_seed": ds, "train_seed": ts, "score": base + shift + float(rng.normal(0.0, 0.005))})
    res = hierarchical_paired_comparison(pd.DataFrame(rows_a), pd.DataFrame(rows_b), value_col="score")
    assert res["n_data_clusters"] == 5
    assert res["n_paired_runs"] == 25
    assert res["n_clusters_positive"] == 5
    assert res["p_sign_flip_cluster"] == pytest.approx(2.0 / 32.0)  # 0.0625 exact for 5 clusters!
    assert res["p_ttest_cluster"] < 0.001
    adj = holm_adjust([0.01, 0.04, 0.20])
    assert adj == pytest.approx([0.03, 0.08, 0.20])


def test_06_end_to_end_tiny_train_and_fixed_tokenization(tmp_path: Path) -> None:
    """Smoke-test dataset build + UCOGL training + triplet snapshot + fixed patch_size=4 across H=12 and H=48."""
    cfg = {
        "project": {"device": "cpu"},
        "model": {"hidden_dim": 32, "num_heads": 2, "num_layers": 1, "patch_size": 4, "patch_stride": 2, "dropout": 0.0},
        "training": {"groups_per_batch": 2, "epochs": 2, "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 1e-4, "grad_clip": 1.0, "early_stopping_patience": 2},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "triplets_per_batch": 32, "normalize_scales": True},
    }
    for h_len in (12, 48):
        ub = build_ucogl_dataset_bundle(
            mechanism="gaussian_var", task_mode="condition_aware", history_length=h_len, prediction_length=12,
            n_train_groups=2, n_val_groups=2, n_test_groups=2, anchors_per_group=4,
            n_reps=4, mc_per_rep=8, mc_test_ref=16, data_seed=901, cache_dir=tmp_path / "cache",
        )
        rdir = tmp_path / f"run_H{h_len}"
        res = train_and_eval_ucogl(ub, cfg, "UCOGL", train_seed=77, run_dir=rdir, save_triplet_snapshot=True, resume=False)
        assert res["patch_size"] == 4 and res["patch_stride"] == 2
        assert (rdir / "triplet_reliability_snapshot.npz").exists()
        assert np.isfinite(res["test"]["within_c_spearman"])


def test_07_legacy_v1_to_v221_immutability_sha256() -> None:
    """Verify all 165 protected V1, V2, V2.1, V2.2, and V2.2.1 files remain 100% unmodified."""
    snap_path = PROJECT_ROOT / "reports/ucogl_final_validation/v1_to_v221_protection_snapshot.json"
    assert snap_path.exists(), "Protection snapshot missing"
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    for rel, expected in snap["sha256"].items():
        p = PROJECT_ROOT / rel
        assert p.exists(), f"Protected legacy file deleted: {rel}"
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual == expected, f"Protected legacy file modified: {rel}"


def test_fixed_triplet_count_ranking_loss_and_labels() -> None:
    groups = torch.zeros(4, dtype=torch.long)
    points = torch.tensor([[0.0, 0.1, 0.2, 1.1], [0.1, 0.0, 0.4, 0.8],
                           [0.2, 0.4, 0.0, 1.0], [1.1, 0.8, 1.0, 0.0]])
    descriptors = {k: torch.zeros(4, 2) for k in ("location", "temporal", "coupling", "tail_mode")}
    embedding = torch.arange(8, dtype=torch.float32).reshape(4, 2) / 10
    config = dict(method="UCOGL", normalize_scales=False, normalize_rank_weights=False, tau_temp=0.2)
    objective = UCOGLObjective(**config)
    out = objective({"embedding": embedding, "descriptors": descriptors}, descriptors, points,
                    groups, dist_reps_batch=points.repeat(16, 1, 1))
    record = out["triplet_logs"]
    dz = torch.cdist(embedding, embedding) / np.sqrt(embedding.shape[1])
    logits = (dz[record["i"], record["k"]] - dz[record["i"], record["j"]]) / config["tau_temp"]
    expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, record["p_hat"], reduction="none")
    torch.testing.assert_close(out["ranking_loss"], (expected * record["weight"]).mean())


def test_retrieval_scoring_coverage_and_reference_regret() -> None:
    retrieved = np.array([[[[0.0, 0.0]], [[1.0, 1.0]]]] * 2)
    observed = np.array([[[0.5, 0.5]], [[0.5, 2.0]]])
    weights = np.full((2, 2), 0.5)
    indices = np.array([[0, 1], [1, 2]])
    reference = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    result = evaluate_ucogl_retrieval(retrieved, weights, indices, reference, retrieved, observed, np.ones(2))
    assert result["retrieval_regret"] == pytest.approx(0.5)
    assert result["topk_retrieval_accuracy"] == pytest.approx(0.75)
    assert result["coordinate_marginal_coverage_90"] == pytest.approx(0.75)
    assert result["joint_rectangle_coverage_90"] == pytest.approx(0.50)
    assert joint_rectangle_coverage(retrieved[:1], weights[:1], observed[:1], 0.80) == 1.0
    assert retrieval_geometry(np.array([[0, 1]]), reference[:1])["retrieval_regret"] == 0.0
    assert np.isfinite(result["local_w1"])


def test_partitioned_rng_and_fixed_evaluation_panel(tmp_path: Path) -> None:
    settings = dict(mechanism="gaussian_var", history_length=12, prediction_length=6,
                    data_seed=123, n_train_groups=2, n_val_groups=2, n_test_groups=2, n_reps=2,
                    mc_per_rep=4, mc_test_ref=8, cache_dir=tmp_path, evaluation_anchors_per_group=4)
    a = build_ucogl_dataset_bundle(**settings, anchors_per_group=3, rng_scheme="partitioned_v2")
    b = build_ucogl_dataset_bundle(**settings, anchors_per_group=6, rng_scheme="partitioned_v2")
    old = build_ucogl_dataset_bundle(**settings, anchors_per_group=3)
    assert a.cache_key != old.cache_key
    assert a.n_train == 6 and b.n_train == 12
    np.testing.assert_array_equal(a.validation.history_raw, b.validation.history_raw)
    np.testing.assert_array_equal(a.test.future_observed_raw, b.test.future_observed_raw)
    assert not np.array_equal(a.test.history_raw, old.test.history_raw)
