import numpy as np
import pytest

from experiments.v2_3_2_r1_audit import COVARIANCE_CASES, SIMULATION_SEED, simulate_variance
from experiments.v2_3_2_theory_validation.variance_decomposition import variance_components


@pytest.mark.parametrize("seed_offset,case", list(enumerate(COVARIANCE_CASES)), ids=list(COVARIANCE_CASES))
def test_nested_variance_matches_expectations(seed_offset, case):
    result = simulate_variance(COVARIANCE_CASES[case], SIMULATION_SEED + seed_offset)
    for component in ("history", "future", "total"):
        assert abs(result[f"{component}_z"]) < 5
    assert result["pooled_identity_max_abs"] < 1e-12


def test_negative_history_estimate_is_not_truncated():
    g = np.repeat([[1.0, 2.0, 3.0]], 4, axis=0)
    h, f, total, pooled, error = variance_components(g)
    assert h == pytest.approx(-1 / 3)
    assert f == 1
    assert total == pytest.approx(2 / 3)
    assert total == pytest.approx(pooled)
    assert error < 1e-14


@pytest.mark.parametrize("shape", [(1, 5), (5, 1)])
def test_nested_variance_requires_two_histories_and_two_clouds(shape):
    with pytest.raises(ValueError, match="at least two histories and two clouds"):
        variance_components(np.zeros(shape))
