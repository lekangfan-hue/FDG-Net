"""V2 Test 3: Conditional sampling and strict verification of History-only, Condition-only, and Joint modes."""

from __future__ import annotations

import numpy as np

from fdgnet.oracle.empirical_w1 import compute_oracle_w1
from fdgnet.v2.oracle import (
    HistoryStateOracle,
    OracleSpec,
    sample_future_conditional,
    validate_condition_only_analytic_w1,
)


def test_history_only_mode_invariants() -> None:
    oracle = HistoryStateOracle(OracleSpec(mechanism="temporal", dependency_mode="history_only"))
    rng = np.random.default_rng(10)
    h_low = oracle.sample_history(0, 1, rng)[0]  # phi=0.15
    h_high = oracle.sample_history(2, 1, rng)[0]  # phi=0.82
    c_a = np.array([-0.9, 0.0, 0.0, 0.0], dtype=np.float32)
    c_b = np.array([+0.9, 0.0, 0.0, 0.0], dtype=np.float32)

    # Changing C MUST NOT change conditional future distribution
    y_ca = sample_future_conditional(oracle, h_high, c_a, n_mc=64, seed=77)
    y_cb = sample_future_conditional(oracle, h_high, c_b, n_mc=64, seed=77)
    np.testing.assert_allclose(y_ca, y_cb, atol=1e-6)

    # Fixed C, changing S/X MUST change future autocorrelation significantly
    y_low = sample_future_conditional(oracle, h_low, c_a, n_mc=256, seed=88)
    y_high = sample_future_conditional(oracle, h_high, c_a, n_mc=256, seed=88)
    ac_low = np.corrcoef(y_low[:, :-1, 0].ravel(), y_low[:, 1:, 0].ravel())[0, 1]
    ac_high = np.corrcoef(y_high[:, :-1, 0].ravel(), y_high[:, 1:, 0].ravel())[0, 1]
    assert ac_high > ac_low + 0.40


def test_condition_only_mode_invariants_and_analytic_w1() -> None:
    oracle = HistoryStateOracle(OracleSpec(mechanism="temporal", dependency_mode="condition_only"))
    rng = np.random.default_rng(20)
    h_low = oracle.sample_history(0, 1, rng)[0]
    h_high = oracle.sample_history(2, 1, rng)[0]
    c_a = np.array([-0.9, 0.0, 0.0, 0.0], dtype=np.float32)
    c_b = np.array([+0.9, 0.0, 0.0, 0.0], dtype=np.float32)

    # Fixed C, changing X and S MUST produce IDENTICAL future trajectory with same seed (Y _|_ X,S | C)
    y_h0 = sample_future_conditional(oracle, h_low, c_a, n_mc=64, seed=55)
    y_h2 = sample_future_conditional(oracle, h_high, c_a, n_mc=64, seed=55)
    np.testing.assert_allclose(y_h0, y_h2, atol=1e-6)

    # Changing C shifts future by exact mu(c_b) - mu(c_a)
    y_cb = sample_future_conditional(oracle, h_low, c_b, n_mc=64, seed=55)
    expected_diff = oracle.condition_shift(c_b) - oracle.condition_shift(c_a)
    np.testing.assert_allclose((y_cb - y_h0).mean(axis=(0, 1)), expected_diff, atol=1e-5)

    # Analytic W1 validation matches CRN empirical W1 to machine precision and equals 0 within group
    check = validate_condition_only_analytic_w1(seed=42)
    assert check["max_abs_diff_vs_analytic"] < 1e-5
    assert check["within_group_max_w1"] < 1e-6
    assert check["between_group_mean_w1"] > 0.05


def test_joint_mode_invariants() -> None:
    oracle = HistoryStateOracle(OracleSpec(mechanism="temporal", dependency_mode="joint"))
    rng = np.random.default_rng(30)
    h_low = oracle.sample_history(0, 1, rng)[0]
    h_high = oracle.sample_history(2, 1, rng)[0]
    c_a = np.array([-0.9, 0.0, 0.0, 0.0], dtype=np.float32)
    c_b = np.array([+0.9, 0.0, 0.0, 0.0], dtype=np.float32)

    # Fixed C, changing X/S changes future dynamics
    y_low = sample_future_conditional(oracle, h_low, c_a, n_mc=200, seed=99)
    y_high = sample_future_conditional(oracle, h_high, c_a, n_mc=200, seed=99)
    ac_low = np.corrcoef(y_low[:, :-1, 0].ravel(), y_low[:, 1:, 0].ravel())[0, 1]
    ac_high = np.corrcoef(y_high[:, :-1, 0].ravel(), y_high[:, 1:, 0].ravel())[0, 1]
    assert ac_high > ac_low + 0.40

    # Fixed X/S, changing C shifts future location by exact mu(c_b) - mu(c_a)
    y_cb = sample_future_conditional(oracle, h_high, c_b, n_mc=200, seed=99)
    expected_diff = oracle.condition_shift(c_b) - oracle.condition_shift(c_a)
    np.testing.assert_allclose(
        (y_cb.astype(np.float64) - y_high.astype(np.float64)).mean(axis=(0, 1)),
        expected_diff,
        atol=1e-5,
    )

    # W1 across different histories at same C is strictly positive
    w1_within = compute_oracle_w1(y_low[:32], y_high[:32], scales=np.ones(5))
    assert w1_within > 0.1
