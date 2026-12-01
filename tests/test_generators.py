"""Tests 1-8: All five Oracle generators (shapes, fixed-history sampling, statistical properties)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import kurtosis

from fdgnet.data import (
    GENERATOR_REGISTRY,
    GaussianVARGenerator,
    MixtureVARGenerator,
    RegimeSwitchingVARGenerator,
    StudentTVARGenerator,
    VARGARCHGenerator,
    build_generator,
)
from fdgnet.utils.config import load_config


ALL_GENERATORS = list(GENERATOR_REGISTRY.keys())


@pytest.mark.parametrize("gen_name", ALL_GENERATORS)
def test_all_generators_output_shapes(gen_name: str) -> None:
    """Test 1: Verify output dimensions across all 5 generators."""
    cfg = load_config(generator=gen_name)
    gen = build_generator(cfg)
    H = cfg["data"]["history_length"]
    T = cfg["data"]["prediction_length"]
    D = cfg["data"]["num_variables"]
    q = cfg["data"]["condition_dim"]

    batch = gen.sample_history_contexts(n_samples=6, split="train", seed=42)
    assert batch.history.shape == (6, H, D)
    assert batch.condition.shape == (6, q)
    assert batch.time_position.shape == (6, 1)
    assert batch.future.shape == (6, T, D)
    assert np.all(np.isfinite(batch.history))
    assert np.all(np.isfinite(batch.future))
    assert np.all((batch.time_position >= 0.0) & (batch.time_position <= 1.0))

    mc = gen.sample_future_conditional(
        history=batch.history[0],
        condition=batch.condition[0],
        time_position=float(batch.time_position[0, 0]),
        n_mc=16,
        seed=123,
    )
    assert mc.shape == (16, T, D)
    assert np.all(np.isfinite(mc))


@pytest.mark.parametrize("gen_name", ALL_GENERATORS)
def test_oracle_fixed_history_resampling(gen_name: str) -> None:
    """Test 2: Fixed history repeated sampling preserves conditional distribution consistency."""
    cfg = load_config(generator=gen_name)
    gen = build_generator(cfg)
    batch = gen.sample_history_contexts(n_samples=2, split="train", seed=17)

    # Same seed -> exact identical trajectories
    mc1 = gen.sample_future_conditional(
        batch.history[0], batch.condition[0], float(batch.time_position[0, 0]), n_mc=64, seed=99
    )
    mc1_repeat = gen.sample_future_conditional(
        batch.history[0], batch.condition[0], float(batch.time_position[0, 0]), n_mc=64, seed=99
    )
    np.testing.assert_allclose(mc1, mc1_repeat, atol=1e-6)

    # Large ensembles with different seeds share similar conditional mean
    mc_a = gen.sample_future_conditional(
        batch.history[0], batch.condition[0], float(batch.time_position[0, 0]), n_mc=256, seed=101
    )
    mc_b = gen.sample_future_conditional(
        batch.history[0], batch.condition[0], float(batch.time_position[0, 0]), n_mc=256, seed=202
    )
    mean_diff = np.mean(np.abs(mc_a.mean(axis=0) - mc_b.mean(axis=0)))
    overall_std = np.std(mc_a) + 1e-6
    assert mean_diff < 0.35 * overall_std


@pytest.mark.parametrize("gen_name", ALL_GENERATORS)
def test_different_seeds_produce_different_trajectories(gen_name: str) -> None:
    """Test 3: Different MC seeds yield genuinely distinct future trajectories for fixed history."""
    cfg = load_config(generator=gen_name)
    gen = build_generator(cfg)
    batch = gen.sample_history_contexts(n_samples=1, split="train", seed=5)

    mc_a = gen.sample_future_conditional(
        batch.history[0], batch.condition[0], float(batch.time_position[0, 0]), n_mc=16, seed=1
    )
    mc_b = gen.sample_future_conditional(
        batch.history[0], batch.condition[0], float(batch.time_position[0, 0]), n_mc=16, seed=2
    )
    assert not np.allclose(mc_a, mc_b)
    assert np.linalg.norm(mc_a - mc_b) > 1.0


def test_gaussian_var_statistical_properties() -> None:
    """Test 4: Gaussian VAR has nonzero cross-variable correlation, positive autocorr, and near-zero excess kurtosis."""
    gen = GaussianVARGenerator(
        history_length=48,
        prediction_length=24,
        num_variables=5,
        nonstationary_delta=0.0,
        autocorr_strength=0.65,
        corr_rho=0.55,
        base_seed=42,
    )
    batch = gen.sample_history_contexts(n_samples=80, split="train", seed=42)
    x = batch.history  # [80, 48, 5]

    # Lag-1 autocorrelation should be clearly positive
    ac_vals = [np.corrcoef(x[:, :-1, d].ravel(), x[:, 1:, d].ravel())[0, 1] for d in range(5)]
    assert np.mean(ac_vals) > 0.35

    # Cross-variable correlation should be nonzero
    flat = x.reshape(-1, 5)
    corr_mat = np.corrcoef(flat, rowvar=False)
    off_diag = corr_mat[~np.eye(5, dtype=bool)]
    assert np.mean(np.abs(off_diag)) > 0.15

    # Excess kurtosis of Gaussian innovations should be small
    mc = gen.sample_future_conditional(x[0], np.zeros(4), 0.25, n_mc=1000, seed=7)
    step0_kurt = np.mean([abs(kurtosis(mc[:, 0, d], fisher=True)) for d in range(5)])
    assert step0_kurt < 0.8


def test_student_var_heavy_tail_and_covariance_matching() -> None:
    """Test 5: Student-t VAR exhibits heavier tails at nu=3 than nu=8 while preserving covariance."""
    gen_nu3 = StudentTVARGenerator(fixed_df=3.0, base_seed=42)
    gen_nu8 = StudentTVARGenerator(fixed_df=8.0, base_seed=42)

    zero_hist = np.zeros((48, 5), dtype=np.float32)
    zero_cond = np.zeros((4,), dtype=np.float32)

    mc_3 = gen_nu3.sample_future_conditional(zero_hist, zero_cond, 0.5, n_mc=4000, seed=10)
    mc_8 = gen_nu8.sample_future_conditional(zero_hist, zero_cond, 0.5, n_mc=4000, seed=11)

    # First-step innovations should have heavier excess kurtosis for nu=3 than nu=8
    kurt_3 = float(np.mean([kurtosis(mc_3[:, 0, d], fisher=True) for d in range(5)]))
    kurt_8 = float(np.mean([kurtosis(mc_8[:, 0, d], fisher=True) for d in range(5)]))
    assert kurt_3 > kurt_8 + 1.0
    assert kurt_3 > 2.0

    # Variance-matched scaling: std at step 0 should be close across nu=3 and nu=8
    std_3 = float(np.mean(np.std(mc_3[:, 0, :], axis=0)))
    std_8 = float(np.mean(np.std(mc_8[:, 0, :], axis=0)))
    assert abs(std_3 - std_8) / max(std_8, 1e-6) < 0.20


def test_mixture_var_multimodality() -> None:
    """Test 6: Mixture VAR produces multimodal future trajectories under fixed history."""
    gen = MixtureVARGenerator(num_modes=3, mode_drift_scale=1.6, noise_scale=0.30, base_seed=42)
    # Near-zero history & condition -> balanced mode weights across K=3 modes
    hist = np.zeros((48, 5), dtype=np.float32)
    cond = np.zeros((4,), dtype=np.float32)
    weights = gen.compute_mode_weights(hist, cond)
    assert weights.shape == (3,)
    assert np.isclose(np.sum(weights), 1.0)
    assert np.all(weights > 0.20)

    mc = gen.sample_future_conditional(hist, cond, 0.5, n_mc=300, seed=55)
    # End-of-horizon means should cluster into distinct modes -> large spread relative to within-mode noise
    end_pts = mc[:, -1, :]  # [300, 5]
    # Check Sarle's bimodality coefficient on top principal component > 0.555 (multimodal indicator)
    centered = end_pts - end_pts.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    pc1 = centered @ vh[0]
    pc1_z = (pc1 - pc1.mean()) / (pc1.std() + 1e-8)
    skew = float(np.mean(pc1_z**3))
    kurt_raw = float(np.mean(pc1_z**4))
    bimodality_coeff = (skew**2 + 1.0) / max(kurt_raw, 1e-6)
    assert bimodality_coeff > 0.55


def test_var_garch_volatility_clustering() -> None:
    """Test 7: VAR-GARCH displays positive autocorrelation of squared innovations and responds to high-vol history."""
    gen = VARGARCHGenerator(base_seed=42)
    batch = gen.sample_history_contexts(n_samples=60, split="train", seed=42)

    # Volatility clustering: positive lag-1 autocorrelation of squared diffs
    diffs = np.diff(batch.history, axis=1)
    sq_diffs = diffs**2
    ac_sq = [
        np.corrcoef(sq_diffs[:, :-1, d].ravel(), sq_diffs[:, 1:, d].ravel())[0, 1]
        for d in range(5)
    ]
    assert np.mean(ac_sq) > 0.08

    # High-volatility history must lead to larger future dispersion than calm history
    calm_hist = np.zeros((48, 5), dtype=np.float32)
    shock_hist = np.zeros((48, 5), dtype=np.float32)
    shock_hist[-6:, :] = np.array([3.5, -3.5, 4.0, -4.0, 3.0], dtype=np.float32)[None, :]
    cond = np.zeros((4,), dtype=np.float32)

    mc_calm = gen.sample_future_conditional(calm_hist, cond, 0.5, n_mc=200, seed=12)
    mc_shock = gen.sample_future_conditional(shock_hist, cond, 0.5, n_mc=200, seed=12)
    assert np.std(mc_shock[:, :4, :]) > 1.3 * np.std(mc_calm[:, :4, :])


def test_regime_switching_var_transitions_and_posterior() -> None:
    """Test 8: Regime-switching VAR exhibits regime transitions and accurate history-only HMM posterior."""
    gen = RegimeSwitchingVARGenerator(base_seed=42)
    batch = gen.sample_history_contexts(n_samples=40, split="train", seed=42)

    true_states = batch.metadata["true_end_states"]
    posteriors = batch.metadata["filtered_posteriors"]

    # Both regimes should appear across samples
    assert len(np.unique(true_states)) == 2
    # Posteriors are valid probability distributions
    assert posteriors.shape == (40, 2)
    np.testing.assert_allclose(posteriors.sum(axis=1), np.ones(40), atol=1e-5)

    # History-only HMM posterior should classify true end regime well above chance (> 75%)
    pred_states = np.argmax(posteriors, axis=1)
    acc = float(np.mean(pred_states == true_states))
    assert acc > 0.75
