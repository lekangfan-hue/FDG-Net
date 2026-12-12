import numpy as np
import pytest
import torch

from experiments.v2_3_finite_sample_geometry.design import config
from experiments.v2_3_finite_sample_geometry.estimation import (
    _many_distances,
    calculate,
    fit_weights,
    fit_weights_legacy_global,
    future_clouds,
    historical_likelihoods,
    margins,
    pair_to_triplets,
)
from experiments.v2_3_finite_sample_geometry.oracle import panel, role_seed
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories


SETTINGS = {"pseudocount": 0.5, "max_iterations": 100, "tolerance": 1e-4}


@pytest.fixture
def likelihoods():
    # Context 1 sets the stop for replicate 1. Replicate 0 changes on its
    # first step but is already below tolerance, exposing extra legacy steps.
    odds = np.array([[1.0002, 1.002, 1.0], [1.0003, 1.004, 1.0]])
    values = np.ones((2, 3, 12, 2))
    values[..., 0] = odds[..., None]
    return values


def test_single_replicate_matches_batch(likelihoods):
    batch = fit_weights(likelihoods, SETTINGS)
    for b in range(likelihoods.shape[1]):
        single = fit_weights(likelihoods[:, b:b + 1], SETTINGS)
        np.testing.assert_array_equal(single.weights[:, 0], batch.weights[:, b])
        np.testing.assert_array_equal(single.context_change[:, 0], batch.context_change[:, b])
        np.testing.assert_array_equal(single.iterations[0], batch.iterations[b])
        np.testing.assert_array_equal(single.converged[0], batch.converged[b])
        np.testing.assert_array_equal(single.final_change[0], batch.final_change[b])


def test_perturbing_one_replicate_leaves_others_unchanged(likelihoods):
    modified = likelihoods.copy()
    modified[:, 1] = 1
    before = fit_weights(likelihoods, SETTINGS)
    after = fit_weights(modified, SETTINGS)
    keep = [0, 2]
    np.testing.assert_array_equal(before.weights[:, keep], after.weights[:, keep])
    np.testing.assert_array_equal(before.context_change[:, keep], after.context_change[:, keep])
    np.testing.assert_array_equal(before.iterations[keep], after.iterations[keep])
    np.testing.assert_array_equal(before.converged[keep], after.converged[keep])
    np.testing.assert_array_equal(before.final_change[keep], after.final_change[keep])
    assert before.iterations[1] > after.iterations[1]
    assert not np.array_equal(before.weights[:, 1], after.weights[:, 1])

    # The same perturbation exercises the original defect on this fixture.
    old, _, old_steps = fit_weights_legacy_global(likelihoods, SETTINGS)
    old_modified, _, old_modified_steps = fit_weights_legacy_global(modified, SETTINGS)
    assert old_steps > old_modified_steps
    assert not np.array_equal(old[:, 0], old_modified[:, 0])


def test_replicate_permutation_equivariance(likelihoods):
    order = [2, 0, 1]
    original = fit_weights(likelihoods, SETTINGS)
    permuted = fit_weights(likelihoods[:, order], SETTINGS)
    np.testing.assert_array_equal(permuted.weights, original.weights[:, order])
    np.testing.assert_array_equal(permuted.context_change, original.context_change[:, order])
    np.testing.assert_array_equal(permuted.iterations, original.iterations[order])
    np.testing.assert_array_equal(permuted.converged, original.converged[order])
    np.testing.assert_array_equal(permuted.final_change, original.final_change[order])


def test_fast_replicate_freezes_while_slow_replicate_runs(likelihoods):
    first = fit_weights(likelihoods, dict(SETTINGS, max_iterations=1))
    limited = fit_weights(likelihoods, dict(SETTINGS, max_iterations=2))
    fitted = fit_weights(likelihoods, SETTINGS)
    np.testing.assert_array_equal(limited.iterations, [1, 2, 1])
    np.testing.assert_array_equal(limited.converged, [True, False, True])
    assert limited.final_change[1] > SETTINGS["tolerance"]
    assert fitted.iterations[1] > limited.iterations[1]
    assert fitted.converged.all()
    np.testing.assert_array_equal(fitted.weights[:, 0], first.weights[:, 0])
    assert not np.array_equal(fitted.weights[:, 1], first.weights[:, 1])
    context_only = fit_weights(likelihoods[:1, 1:2], SETTINGS)
    assert fitted.iterations[1] > context_only.iterations[0]
    # Reaching the tolerance on the final allowed update counts as convergence.
    at_cap = fit_weights(likelihoods, dict(SETTINGS, max_iterations=int(fitted.iterations[1])))
    np.testing.assert_array_equal(at_cap.converged, fitted.converged)


def test_same_input_gives_identical_fit_and_diagnostics(likelihoods):
    first = fit_weights(likelihoods, SETTINGS)
    second = fit_weights(likelihoods, SETTINGS)
    for first_array, second_array in zip(first, second):
        np.testing.assert_array_equal(first_array, second_array)


def test_em_normalizes_mixture_weights_and_uses_original_update():
    likelihoods = np.random.default_rng(132).uniform(size=(5, 4, 11, 3))
    first = fit_weights(likelihoods, dict(SETTINGS, max_iterations=1))
    post = likelihoods / likelihoods.sum(axis=-1, keepdims=True)
    expected = (post.sum(axis=-2) + 0.5) / (11 + 3 * 0.5)
    np.testing.assert_allclose(first.weights, expected, atol=1e-15, rtol=0)
    fit = fit_weights(likelihoods, SETTINGS)
    assert np.all(fit.weights >= 0)
    np.testing.assert_allclose(fit.weights.sum(axis=-1), 1, atol=1e-15, rtol=0)
    np.testing.assert_array_equal(fit.final_change, fit.context_change.max(axis=0))


def test_calculate_exports_replicate_diagnostics():
    cfg = dict(config("factorial"), contexts=3, B=3, vote_clouds=2, normalization_draws=4)
    bank = panel("gaussian", 2, cfg["first_seed"], cfg)
    result = calculate(bank, cfg, [(16, 8), (4, 8)], torch.device("cpu"))
    expected = fit_weights(historical_likelihoods(bank, 16, 3), cfg["EM"])
    np.testing.assert_array_equal(result["M_levels"], [4, 16])
    np.testing.assert_array_equal(result["fitted_weights"][1], expected.weights)
    np.testing.assert_array_equal(result["em_last_change"][1], expected.context_change)
    np.testing.assert_array_equal(result["em_final_change"][1], expected.final_change)
    np.testing.assert_array_equal(result["em_converged"][1], expected.converged)
    np.testing.assert_array_equal(result["em_iterations"][1], expected.iterations)
    assert result["em_iterations"].shape == (2, 3)
    assert result["distance"].shape == (2, 3, 3, 3)


@pytest.mark.parametrize("family", config("factorial")["mechanisms"])
def test_oracle_future_cloud_and_gap_isolation(family):
    cfg = dict(config("factorial"), contexts=3, normalization_draws=4)
    bank = panel(family, 2, cfg["first_seed"], cfg)
    original = historical_likelihoods(bank, 8, 3)
    np.testing.assert_array_equal(historical_likelihoods(bank, 8, 3), original)
    changed = original.copy()
    changed[:, 1] = 0.001
    changed[:, 1, :, 0] = 1
    fit = fit_weights(original, cfg["EM"])
    weights = fit_weights(changed, cfg["EM"]).weights
    samples = future_clouds(bank, fit.weights, 3, 8)
    perturbed = future_clouds(bank, weights, 3, 8)
    np.testing.assert_array_equal(samples[[0, 2]], perturbed[[0, 2]])
    assert not np.array_equal(samples[1], perturbed[1])
    assert not np.array_equal(samples[0, 0], samples[0, 1])

    # Verify cloud c is the c-th disjoint slice of the raw stream.
    direct = bank.draw(0, 24, "finite_future", 0, weights=fit.weights[0, 0])
    for c in range(3):
        np.testing.assert_array_equal(samples[0, c, 0], direct[c * 8:(c + 1) * 8])
    roots = {role_seed(bank.key, "finite_history", i) for i in range(3)}
    roots.update(role_seed(bank.key, "finite_future", b, i) for b in range(3) for i in range(3))
    assert len(roots) == 12

    _, left, right = pair_to_triplets(bank.pairs, len(bank.histories))
    zs = [transform_trajectories(paths, bank.scales, TRAJECTORY) for paths in (samples, perturbed)]
    gaps = [margins(_many_distances(z, bank.pairs, torch.device("cpu")), left, right) for z in zs]
    np.testing.assert_array_equal(gaps[0][[0, 2]], gaps[1][[0, 2]])
    assert not np.array_equal(gaps[0][1], gaps[1][1])
