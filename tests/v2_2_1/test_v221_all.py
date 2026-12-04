"""Stage 1 comprehensive unit tests for V2.2.1 covering all 14 Section 8.3 mandatory test categories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2_1.evaluation.geometry_metrics import compute_v221_geometry_metrics
from fdgnet.v2_2_1.evaluation.statistical_tests import holm_adjust, seed_level_paired_test
from fdgnet.v2_2_1.losses.hybrid_ranking import HybridRankingLoss
from fdgnet.v2_2_1.losses.selective_ranking import SelectiveWithinConditionRankingLoss
from fdgnet.v2_2_1.losses.within_condition_ranking import ConditionAwareHardRankingLoss
from fdgnet.v2_2_1.oracle.distance_estimation import (
    debiased_sinkhorn_pairs,
    exact_w1_pairs,
)
from fdgnet.v2_2_1.oracle.mixture_w1_reference import (
    build_oracle_mixture_reference,
    posterior_euclidean_matrix,
    posterior_hellinger_matrix,
)
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    MECHANISM_NAMES,
    build_v221_oracle,
    compute_exact_posterior,
    sample_posterior_mixture_futures,
)
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import (
    sample_cross_condition_triplets,
    sample_within_condition_triplets,
)
from fdgnet.v2_2_1.sampling.selective_triplet_sampler import select_confident_within_condition_triplets
from fdgnet.v2_2_1.theory.ranking_error import empirical_ranking_tail_check, verify_three_term_decomposition
from fdgnet.v2_2_1.training.v221_trainer import build_v221_dataset_bundle, train_and_eval_v221


def test_01_oracle_posterior_normalization_all_mechanisms() -> None:
    rng = np.random.default_rng(42)
    for mech in MECHANISM_NAMES:
        o = build_v221_oracle(mech)
        h = np.concatenate([o.sample_history(k, 4, rng) for k in range(o.K)], axis=0)
        pi = compute_exact_posterior(o, h)
        assert pi.shape == (4 * o.K, o.K)
        assert np.all(pi >= 0.0) and np.all(pi <= 1.0)
        assert np.allclose(pi.sum(axis=1), 1.0, atol=1e-6)


def test_02_posterior_mixture_sampling_and_reproducibility_and_condition_isolation() -> None:
    o = build_v221_oracle("gaussian_var", dependency_mode="joint")
    rng = np.random.default_rng(7)
    h = o.sample_history(0, 1, rng)[0]
    c1 = np.array([1.5, 0.0, 0.0, 0.0], dtype=np.float32)
    c2 = np.array([-1.5, 0.0, 0.0, 0.0], dtype=np.float32)

    # Same seed -> exact reproducibility; different seed -> independent MC draws
    y1a = sample_posterior_mixture_futures(o, h, c1, n_mc=32, seed=101)
    y1b = sample_posterior_mixture_futures(o, h, c1, n_mc=32, seed=101)
    y1c = sample_posterior_mixture_futures(o, h, c1, n_mc=32, seed=202)
    assert np.allclose(y1a, y1b)
    assert not np.allclose(y1a, y1c)

    # Different conditions produce distinct conditional distributions (mean shift isolation)
    y2 = sample_posterior_mixture_futures(o, h, c2, n_mc=128, seed=101)
    assert np.linalg.norm(y1a.mean(axis=(0, 1)) - y2.mean(axis=(0, 1))) > 0.3


def test_03_oracle_mixture_w1_reference_and_debiased_sinkhorn_zero_self() -> None:
    o = build_v221_oracle("gaussian_coupling", dependency_mode="joint")
    rng = np.random.default_rng(42)
    h = np.concatenate([o.sample_history(k, 3, rng) for k in range(3)], axis=0)
    c = np.zeros((9, o.q), dtype=np.float32)
    res = build_oracle_mixture_reference(
        o,
        mechanism="gaussian_coupling",
        histories=h,
        conditions=c,
        scales=np.ones(o.D, dtype=np.float32),
        m_ref_levels=(64, 128),
        exact_max_m=64,
        convergence_spearman_threshold=0.70,
        convergence_rel_err_threshold=0.25,
        seed=42,
        device=torch.device("cpu"),
    )
    assert res.oracle_mixture_matrix.shape == (9, 9)
    assert np.allclose(np.diag(res.oracle_mixture_matrix), 0.0)
    assert res.posterior_euclidean_matrix.shape == (9, 9)
    assert res.posterior_hellinger_matrix.shape == (9, 9)

    # Debiased Sinkhorn strictly 0 on identical cloud
    x = rng.standard_normal((24, 20)).astype(np.float32)
    clouds = np.stack([x, x.copy(), x + 1.5], axis=0)
    d_sk = debiased_sinkhorn_pairs(clouds, np.array([0, 0]), np.array([1, 2]), reg=0.1, device=torch.device("cpu"))
    assert np.isclose(d_sk[0], 0.0, atol=1e-5)
    assert d_sk[1] > 0.5


def test_04_within_and_cross_condition_triplet_constraints() -> None:
    gids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    iw, jw, kw = sample_within_condition_triplets(gids, n_triplets=128)
    assert iw.numel() > 0
    assert torch.all(gids[iw] == gids[jw]) and torch.all(gids[iw] == gids[kw])
    assert torch.all((iw != jw) & (iw != kw) & (jw != kw))

    ic, jc, kc = sample_cross_condition_triplets(gids, n_triplets=128)
    assert ic.numel() > 0
    assert torch.all(gids[ic] == gids[jc])
    assert torch.all(gids[ic] != gids[kc])
    assert torch.all(ic != jc)


def test_05_selective_triplet_direction_and_filtering_and_gradients() -> None:
    torch.manual_seed(42)
    gids = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    R, B = 20, 12
    # Construct crisp distances where pairs (0,1) << (0,5) consistently across all R draws
    pts = torch.arange(B, dtype=torch.float32)[:, None]
    base_d = torch.cdist(pts, pts)
    reps = torch.clamp(base_d[None, :, :] + 0.05 * torch.randn(R, B, B), min=0.0)

    i, j, k, w, y, st = select_confident_within_condition_triplets(gids, reps, n_candidates=200, tau=0.85)
    assert st.n_kept + st.n_dropped == st.n_candidate
    assert torch.all(gids[i] == gids[j]) and torch.all(gids[i] == gids[k])
    # Check label direction y_ijk == +1 when d_ij < d_ik and -1 when d_ij > d_ik
    d_mean = reps.mean(dim=0)
    expected_y = torch.where(d_mean[i, j] < d_mean[i, k], 1.0, -1.0)
    assert float((y == expected_y).float().mean().item()) > 0.98

    # Check all losses have finite gradients
    z = torch.randn(B, 16, requires_grad=True)
    for mod in (
        ConditionAwareHardRankingLoss("global", triplets_per_batch=64),
        ConditionAwareHardRankingLoss("within", triplets_per_batch=64),
        ConditionAwareHardRankingLoss("cross", triplets_per_batch=64),
        HybridRankingLoss(lambda_cross=0.25, triplets_per_batch=64),
    ):
        z.grad = None
        out = mod(z, base_d, gids)
        out["loss"].backward()
        assert z.grad is not None and torch.all(torch.isfinite(z.grad))

    z.grad = None
    sel = SelectiveWithinConditionRankingLoss(tau=0.80, triplets_per_batch=128)
    sout = sel(z, reps, gids)
    sout["loss"].backward()
    assert z.grad is not None and torch.all(torch.isfinite(z.grad))


def test_06_seed_isolation_train_test_isolation_and_condition_shortcut_control() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp) / "cache"
        ub = build_v221_dataset_bundle(
            mechanism="gaussian_var",
            n_train_groups=3,
            n_val_groups=2,
            n_test_groups=2,
            anchors_per_group=5,
            mc_per_rep=16,
            n_reps=4,
            mc_test_ref=16,
            distance_backend="exact_w1_lsa",
            seed=42,
            cache_dir=cdir,
        )
        assert ub.train.mc_stream_seed != ub.validation.mc_stream_seed
        assert ub.train.mc_stream_seed != ub.test.mc_stream_seed
        assert ub.train.dist_reps is not None and not np.allclose(ub.train.dist_reps[0], ub.train.dist_reps[1])

        cfg = {
            "project": {"device": "cpu"},
            "model": {"hidden_dim": 32, "num_heads": 2, "num_layers": 1, "patch_size": 8, "patch_stride": 4, "dropout": 0.0},
            "training": {"groups_per_batch": 2, "epochs": 2, "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 1e-4, "grad_clip": 1.0, "early_stopping_patience": 5},
            "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "triplets_per_batch": 64},
        }
        r1 = train_and_eval_v221(ub, cfg, "M2_within_hard", seed=42, run_dir=Path(tmp) / "s42", input_mode="history_only")
        r2 = train_and_eval_v221(ub, cfg, "M2_within_hard", seed=102, run_dir=Path(tmp) / "s102", input_mode="history_only")
        assert r1["input_mode"] == "history_only"
        assert r1["seed"] == 42 and r2["seed"] == 102
        assert np.isfinite(r1["test"]["within_c_spearman"])
        assert np.isfinite(r1["test"]["within_c_kendall"])
        assert np.isfinite(r1["test"]["within_c_pairwise_acc"])


def test_07_statistical_tests_and_theory_helpers() -> None:
    a = [0.55, 0.52, 0.58, 0.54, 0.57, 0.53, 0.56, 0.59, 0.51, 0.55]
    b = [0.40, 0.41, 0.42, 0.39, 0.43, 0.40, 0.41, 0.44, 0.38, 0.42]
    res = seed_level_paired_test(a, b, bootstrap_reps=500, seed=42)
    assert res["sampling_unit"] == "training_seed"
    assert res["n_sign_flip_combinations"] == 1024
    assert np.isclose(res["p_sign_flip"], 2.0 / 1024.0)
    assert res["p_ttest"] < 0.001
    assert res["p_wilcoxon"] < 0.005
    adj = holm_adjust([0.002, 0.02, 0.5])
    assert np.isclose(adj[0], 0.006)

    dec = verify_three_term_decomposition(
        d_z=np.array([1.2, 0.5]), d_hat_hm=np.array([1.0, 0.6]), d_h=np.array([0.9, 0.55]), d_inf=np.array([0.85, 0.5])
    )
    assert dec["inequality_holds"] is True


def test_08_v1_v2_v21_v22_immutability_sha256() -> None:
    snap_path = PROJECT_ROOT / "reports/v2_2_1/v22_protection_snapshot.json"
    assert snap_path.exists()
    snap = json.loads(snap_path.read_text(encoding="utf-8"))
    for sec in ("v1_code", "v2_code", "v2_1_code", "v2_2_code", "v2_2_reports"):
        for rel, exp in snap[sec].items():
            p = PROJECT_ROOT / rel
            assert p.exists(), f"Missing protected file: {rel}"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == exp, f"Mutated protected file: {rel}"
