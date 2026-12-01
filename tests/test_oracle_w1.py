"""Tests 9-11: Oracle empirical W1 metric axioms (symmetry, non-negativity, identity) and Sinkhorn agreement."""

from __future__ import annotations

import numpy as np

from fdgnet.oracle import (
    compute_oracle_descriptors,
    compute_oracle_w1,
    compute_pairwise_w1_matrix,
)


def _make_sample_ensembles() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, size=(32, 24, 5)).astype(np.float32)
    b = rng.normal(1.2, 1.5, size=(32, 24, 5)).astype(np.float32)
    scales = np.ones(5, dtype=np.float64)
    return a, b, scales


def test_oracle_w1_symmetry() -> None:
    """Test 9: Empirical W1(P_a, P_b) == W1(P_b, P_a)."""
    a, b, scales = _make_sample_ensembles()
    w_ab = compute_oracle_w1(a, b, scales=scales, method="exact_lsa")
    w_ba = compute_oracle_w1(b, a, scales=scales, method="exact_lsa")
    assert np.isclose(w_ab, w_ba, atol=1e-6)

    w_ab_sk = compute_oracle_w1(a, b, scales=scales, method="sinkhorn")
    w_ba_sk = compute_oracle_w1(b, a, scales=scales, method="sinkhorn")
    assert np.isclose(w_ab_sk, w_ba_sk, atol=1e-5)


def test_oracle_w1_nonnegativity() -> None:
    """Test 10: Empirical W1 is strictly non-negative and positive for distinct ensembles."""
    a, b, scales = _make_sample_ensembles()
    w_ab = compute_oracle_w1(a, b, scales=scales, method="exact_lsa")
    assert w_ab > 0.0

    ens = np.stack([a, b, a * 0.5 + 0.3], axis=0)
    mat = compute_pairwise_w1_matrix(ens, scales=scales, method="exact_lsa")
    assert mat.shape == (3, 3)
    assert np.all(mat >= 0.0)
    np.testing.assert_allclose(mat, mat.T, atol=1e-6)
    np.testing.assert_allclose(np.diag(mat), np.zeros(3), atol=1e-6)


def test_oracle_w1_identity_is_zero() -> None:
    """Test 11: W1 between identical empirical distributions (even permuted) equals zero."""
    a, _, scales = _make_sample_ensembles()
    perm = np.random.default_rng(99).permutation(a.shape[0])
    a_perm = a[perm]

    w_same = compute_oracle_w1(a, a, scales=scales, method="exact_lsa")
    w_perm = compute_oracle_w1(a, a_perm, scales=scales, method="exact_lsa")
    assert np.isclose(w_same, 0.0, atol=1e-6)
    assert np.isclose(w_perm, 0.0, atol=1e-6)


def test_oracle_descriptors_structure_and_finite() -> None:
    """Verify all four Oracle descriptor groups have expected finite vector shapes."""
    a, _, scales = _make_sample_ensembles()
    desc = compute_oracle_descriptors(a, scales=scales)
    assert set(desc.keys()) == {"location", "temporal", "coupling", "tail_mode"}
    for k, v in desc.items():
        assert v.ndim == 1 and v.shape[0] > 0
        assert np.all(np.isfinite(v)), f"Non-finite values in descriptor {k}"
