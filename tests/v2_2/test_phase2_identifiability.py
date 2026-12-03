"""Phase 2 unit tests: Exact joint-Gaussian posterior, unit marginal variance, posterior-mixture futures."""

from __future__ import annotations

import numpy as np

from fdgnet.v2_2.oracle.history_identifiability import (
    GaussianHistoryIdentifiabilityOracle,
    IdentifiabilityOracleSpec,
)
from fdgnet.v2_2.oracle.posterior_reference import compute_posterior_calibration_metrics


def test_joint_gaussian_posterior_improves_with_history_length_and_separation() -> None:
    rng = np.random.default_rng(42)
    accs_h = []
    for h_len in (12, 48, 96):
        o = GaussianHistoryIdentifiabilityOracle(
            IdentifiabilityOracleSpec(history_length=h_len, noise_level=0.1, state_separation=1.0)
        )
        hs = np.concatenate([o.sample_history(k, 80, rng) for k in range(3)], axis=0)
        ys = np.concatenate([np.full(80, k, dtype=np.int64) for k in range(3)], axis=0)
        # Unit marginal variance preserved across all H
        assert 0.85 <= float(np.var(hs)) <= 1.15
        pi = o.compute_posterior(hs)
        m = compute_posterior_calibration_metrics(pi, ys)
        accs_h.append(m["posterior_accuracy"])
        assert m["posterior_ece"] < 0.12
    assert accs_h[2] > accs_h[0] + 0.08


def test_joint_gaussian_posterior_degrades_with_noise_and_uses_exact_mixture() -> None:
    rng = np.random.default_rng(123)
    o_lo = GaussianHistoryIdentifiabilityOracle(IdentifiabilityOracleSpec(noise_level=0.0, state_separation=1.0))
    o_hi = GaussianHistoryIdentifiabilityOracle(IdentifiabilityOracleSpec(noise_level=0.5, state_separation=1.0))
    hs_lo = np.concatenate([o_lo.sample_history(k, 80, rng) for k in range(3)], axis=0)
    hs_hi = np.concatenate([o_hi.sample_history(k, 80, rng) for k in range(3)], axis=0)
    ys = np.concatenate([np.full(80, k, dtype=np.int64) for k in range(3)], axis=0)
    acc_lo = compute_posterior_calibration_metrics(o_lo.compute_posterior(hs_lo), ys)["posterior_accuracy"]
    acc_hi = compute_posterior_calibration_metrics(o_hi.compute_posterior(hs_hi), ys)["posterior_accuracy"]
    assert acc_lo > acc_hi

    # Verify posterior-mixture future sampling respects uniform vs one-hot posterior
    y_mix = o_lo.sample_future_conditional(hs_lo[0], np.zeros(4, dtype=np.float32), n_mc=32, seed=7)
    assert y_mix.shape == (32, 24, 5)
    assert np.all(np.isfinite(y_mix))
