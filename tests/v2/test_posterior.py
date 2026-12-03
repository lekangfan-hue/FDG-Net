"""V2 Test 2: Exact Bayesian Posterior simplex validity, history-only dependence, and identifiability."""

from __future__ import annotations

import inspect
import numpy as np
import pytest

from fdgnet.v2.oracle import (
    HistoryStateOracle,
    OracleSpec,
    VALID_MECHANISMS,
    compute_posterior_diagnostics,
    compute_state_posterior,
    sample_future_conditional,
)


@pytest.mark.parametrize("mechanism", VALID_MECHANISMS)
def test_posterior_simplex_and_identifiability(mechanism: str) -> None:
    spec = OracleSpec(mechanism=mechanism, dependency_mode="joint")
    oracle = HistoryStateOracle(spec)
    rng = np.random.default_rng(123)

    h_list, s_list = [], []
    for k in range(3):
        h_list.append(oracle.sample_history(k, 40, rng))
        s_list.append(np.full(40, k, dtype=np.int64))
    histories = np.concatenate(h_list, axis=0)
    states = np.concatenate(s_list, axis=0)

    post = compute_state_posterior(oracle, histories)
    assert post.shape == (120, 3)
    assert np.all(np.isfinite(post))
    assert np.all(post >= 0.0)
    np.testing.assert_allclose(post.sum(axis=1), np.ones(120), atol=1e-6)

    diag = compute_posterior_diagnostics(post, states, num_states=3)
    # Must comfortably exceed random chance (0.333) for all 4 mechanisms
    min_acc = 0.90 if mechanism in ("temporal", "coupling") else 0.65
    assert diag["accuracy"] >= min_acc, f"{mechanism} posterior acc too low: {diag['accuracy']}"
    assert diag["nll"] < np.log(3.0)


def test_posterior_uses_only_history_and_sampler_excludes_true_state() -> None:
    # Inspect signatures to verify true_state/future are structurally absent
    post_sig = inspect.signature(compute_state_posterior)
    assert list(post_sig.parameters.keys()) == ["oracle", "histories"]

    samp_sig = inspect.signature(sample_future_conditional)
    assert "true_state" not in samp_sig.parameters
    assert "future" not in samp_sig.parameters
