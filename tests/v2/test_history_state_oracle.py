"""V2 Test 1: HistoryStateOracle dimensions, finiteness, seed determinism, and all 4 mechanism statistics."""

from __future__ import annotations

import numpy as np
import pytest

from fdgnet.v2.oracle import (
    HistoryStateOracle,
    OracleSpec,
    VALID_MECHANISMS,
    VALID_MODES,
    build_equicorrelation_matrix,
    validate_mechanism_statistics,
)


@pytest.mark.parametrize("mechanism", VALID_MECHANISMS)
@pytest.mark.parametrize("mode", VALID_MODES)
def test_oracle_shapes_finite_and_determinism(mechanism: str, mode: str) -> None:
    spec = OracleSpec(mechanism=mechanism, dependency_mode=mode)
    oracle = HistoryStateOracle(spec)

    h1 = oracle.sample_history(state=1, n_trajectories=5, rng=np.random.default_rng(42))
    h1_rep = oracle.sample_history(state=1, n_trajectories=5, rng=np.random.default_rng(42))
    h2 = oracle.sample_history(state=1, n_trajectories=5, rng=np.random.default_rng(99))

    assert h1.shape == (5, 48, 5)
    assert np.all(np.isfinite(h1))
    np.testing.assert_allclose(h1, h1_rep, atol=1e-6)
    assert not np.allclose(h1, h2)

    cond = np.array([0.6, 0.0, 0.0, 0.0], dtype=np.float32)
    y = oracle.sample_observed_future(h1[0], cond, true_state=1, rng=np.random.default_rng(7))
    assert y.shape == (24, 5)
    assert np.all(np.isfinite(y))


def test_equicorrelation_pd_validation() -> None:
    for rho in (-0.18, 0.10, 0.65):
        R = build_equicorrelation_matrix(5, rho)
        assert np.linalg.eigvalsh(R).min() > 0.0
    with pytest.raises(ValueError):
        build_equicorrelation_matrix(5, -0.30)  # Violates rho > -1/4 for D=5


def test_four_mechanisms_statistical_properties() -> None:
    # 1. Temporal: matched marginal variance, strictly ordered lag-1 ACF
    t_res = validate_mechanism_statistics("temporal", n_per_state=150, seed=42)
    t_s = t_res["per_state_stats"]
    for k in range(3):
        assert 0.88 <= t_s[f"state_{k}"]["marginal_var"] <= 1.12
    assert t_s["state_0"]["lag1_autocorr"] < t_s["state_1"]["lag1_autocorr"] - 0.25
    assert t_s["state_1"]["lag1_autocorr"] < t_s["state_2"]["lag1_autocorr"] - 0.20

    # 2. Coupling: matched marginal variance, strictly ordered cross-variable correlation
    c_res = validate_mechanism_statistics("coupling", n_per_state=150, seed=42)
    c_s = c_res["per_state_stats"]
    for k in range(3):
        assert 0.88 <= c_s[f"state_{k}"]["marginal_var"] <= 1.12
    assert c_s["state_0"]["innov_offdiag_corr"] < -0.10
    assert abs(c_s["state_1"]["innov_offdiag_corr"] - 0.10) < 0.06
    assert c_s["state_2"]["innov_offdiag_corr"] > 0.55

    # 3. Heavy-tail: matched variance, heavier tails for nu=4.5 than nu=25 via kurtosis + q99 + exceedance
    h_res = validate_mechanism_statistics("heavy_tail", n_per_state=180, seed=42)
    h_s = h_res["per_state_stats"]
    for k in range(3):
        assert 0.85 <= h_s[f"state_{k}"]["marginal_var"] <= 1.20
    assert h_s["state_0"]["innov_abs_q99"] > h_s["state_2"]["innov_abs_q99"] + 0.30
    assert h_s["state_0"]["innov_tail_exceed_3.0"] > h_s["state_2"]["innov_tail_exceed_3.0"] * 2.0
    assert h_s["state_0"]["innov_excess_kurtosis"] > h_s["state_2"]["innov_excess_kurtosis"] + 1.0

    # 4. Multimodal: matched mean/variance, higher bimodality and lower center mass for alpha=0.85
    m_res = validate_mechanism_statistics("multimodal", n_per_state=150, seed=42)
    m_s = m_res["per_state_stats"]
    for k in range(3):
        assert abs(m_s[f"state_{k}"]["marginal_mean"]) < 0.08
        assert 0.88 <= m_s[f"state_{k}"]["marginal_var"] <= 1.12
    assert m_s["state_2"]["innov_bimodality_coeff"] > m_s["state_0"]["innov_bimodality_coeff"] + 0.12
    assert m_s["state_2"]["innov_center_mass_0.25"] < m_s["state_0"]["innov_center_mass_0.25"] - 0.05
