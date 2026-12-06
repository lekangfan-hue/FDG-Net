"""Dimension adapters and high-precision references for the existing FDG-Net laws."""

from dataclasses import dataclass

import numpy as np
from scipy.special import roots_legendre

from fdgnet.mc_pos.mc_sampling import stream_seed
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.mc_pos.evaluation import safe_rho
from fdgnet.ucogl.distances import _self_l2_means, trajectory_energy_distance_pairs, transform_trajectories
from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle, OracleSpec
from fdgnet.v2_1.oracle.trajectory_heavytail import HeavyTailOracleSpec, TrajectoryHeavyTailOracle
from fdgnet.v2_1.oracle.trajectory_multimodal import TrajectoryMultimodalOracle, TrajectoryMultimodalSpec
from fdgnet.v2_2.oracle.garch_posterior import StationaryGARCHOracle
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    RegimeSwitchingSpec, RegimeSwitchingVAROracle, compute_exact_posterior, sample_posterior_mixture_futures,
)
import torch


def role_seed(key, role, *indices):
    return stream_seed("v2.3", *key, role, *indices)


def build(family, dimension, cfg):
    common = dict(num_variables=dimension, history_length=cfg["anchor_history_length"],
                  prediction_length=cfg["future_horizon"], dependency_mode="joint")
    if family == "gaussian":
        # The constructor initializes coupling slots even in temporal mode.
        unused = {"coupling_rhos": (0.0, .10, .65)} if dimension >= 7 else {}
        return HistoryStateOracle(OracleSpec(mechanism="temporal", **common, **unused))
    if family == "student_t":
        return TrajectoryHeavyTailOracle(HeavyTailOracleSpec(variant="student_t", **common))
    if family == "gaussian_mixture":
        return TrajectoryMultimodalOracle(TrajectoryMultimodalSpec(variant="three_mode_mixture", **common))
    if family == "garch":
        return StationaryGARCHOracle(HeavyTailOracleSpec(variant="garch_clustering", **common))
    if family == "rs_var":
        return RegimeSwitchingVAROracle(RegimeSwitchingSpec(**common))
    raise ValueError(f"Unknown Oracle family {family}")


@dataclass(frozen=True)
class Panel:
    key: tuple
    oracle: object
    histories: np.ndarray
    conditions: np.ndarray
    true_weights: np.ndarray
    scales: np.ndarray
    pairs: tuple

    def draw(self, i, size, role, *indices, weights=None):
        return sample_posterior_mixture_futures(
            self.oracle, self.histories[i], self.conditions[i], size,
            role_seed(self.key, role, *indices, i),
            self.true_weights[i] if weights is None else weights,
        )


def panel(family, dimension, seed, cfg):
    key = (family, dimension, seed)
    o = build(family, dimension, cfg)
    rng = np.random.default_rng(role_seed(key, "context"))
    n = cfg["contexts"]
    states = rng.permutation(np.arange(n) % o.K)
    h = np.stack([o.sample_history(int(state), 1, rng)[0] for state in states])
    c = rng.normal(size=(n, o.q)).astype(np.float32)
    weights = compute_exact_posterior(o, h)
    pairs = np.triu_indices(n, 1)
    temporary = Panel(key, o, h, c, weights, np.ones(dimension), pairs)
    pilot = np.concatenate([temporary.draw(i, cfg["normalization_draws"], "normalization") for i in range(n)])
    scales = np.maximum(pilot.reshape(-1, dimension).std(axis=0), 1e-5)
    return Panel(key, o, h, c, weights, scales, pairs)


def _gaussian_components(bank):
    o = bank.oracle
    length, dim = o.T, o.D
    linear = transform_trajectories(np.eye(length * dim).reshape(-1, length, dim), bank.scales, TRAJECTORY).T.astype(float)
    shifts = np.stack([np.tile(o.condition_shift(c), length) for c in bank.conditions])
    if isinstance(o, HistoryStateOracle):
        times = np.arange(1, length + 1)
        coeff = np.array(o.spec.temporal_phis)
        means = (coeff[None, :, None, None] ** times[None, None, :, None]) * bank.histories[:, None, -1:, :]
        means = means.reshape(len(bank.histories), -1, length * dim) + shifts[:, None, :]
        temporal = [p ** abs(times[:, None] - times) * (1 - p ** (2*np.minimum(times[:, None], times))) for p in coeff]
        cov = [np.kron(c, np.eye(dim)) for c in temporal]
        weights = bank.true_weights
    else:
        means = np.stack(o.three_mode_centers)[None] + shifts[:, None, :]
        cov = [o.three_mode_chol @ o.three_mode_chol.T] * 3
        weights = bank.true_weights @ o.three_mode_weights
    return means @ linear.T, [linear @ c @ linear.T for c in cov], weights


def _quadrature(bank, orders):
    means, covariances, weights = _gaussian_components(bank)
    first, second = bank.pairs
    n = len(means)
    ii = np.r_[np.arange(n), first]
    jj = np.r_[np.arange(n), second]
    cross = np.zeros((len(orders), len(ii)), dtype=float)
    nodes = []
    for order in orders:
        t, w = roots_legendre(order)
        u = (t + 1) / 2
        nodes.append(((u / (1-u))**2, w / (2 * np.sqrt(np.pi) * u**2)))
    spectra = {}
    for k, c_k in enumerate(covariances):
        for l, c_l in enumerate(covariances):
            key = tuple(sorted((k, l)))
            if key not in spectra:
                value, vector = np.linalg.eigh(c_k + c_l)
                spectra[key] = np.maximum(value, 0), vector
            eig, basis = spectra[key]
            diffs = ((means[ii, k] - means[jj, l]) @ basis)**2
            wprod = weights[ii, k] * weights[jj, l]
            for index, (s, integration) in enumerate(nodes):
                shrink = 1.0 + 2.0 * eig[:, None] * s
                log_laplace = -.5 * np.log(shrink).sum(axis=0) - diffs @ (s / shrink)
                expected_norm = -np.expm1(log_laplace) @ integration
                cross[index] += wprod * expected_norm
    return 2*cross[:, n:] - cross[:, first] - cross[:, second]


def _mc_unbiased_squared(bank, samples, device):
    raw = []
    for replicate in range(2):
        cloud = np.stack([bank.draw(i, samples, "distance_reference", samples, replicate) for i in range(len(bank.histories))])
        points = transform_trajectories(cloud, bank.scales, TRAJECTORY)
        values = trajectory_energy_distance_pairs(points, *bank.pairs, device=device)
        within = _self_l2_means(torch.as_tensor(points, device=device), batch_anchors=2).cpu().numpy()
        i, j = bank.pairs
        raw.append(values**2 - (within[i] + within[j])/(samples-1))
    return np.stack(raw)


def reference(bank, cfg, device):
    settings = cfg["reference"]
    rigorous_gaussian = bank.key[0] in ("gaussian", "gaussian_mixture")
    attempts, details = [], []
    if rigorous_gaussian:
        plans = [(max(settings["quadrature_orders"]), _quadrature(bank, settings["quadrature_orders"]))]
        method = "Gaussian Laplace quadrature"
    else:
        plans = ((budget, _mc_unbiased_squared(bank, budget, device)) for budget in settings["draws_per_stream"])
        method = "Independent unbiased squared Energy Monte Carlo"
    for budget, squared in plans:
        baseline = squared[-1] if rigorous_gaussian else squared.mean(axis=0)
        values = np.sqrt(np.maximum(squared, 0))
        estimate = np.sqrt(np.maximum(baseline, 0))
        half_diff = np.abs(values[0]-values[1]) / (1 if rigorous_gaussian else 2)
        relative = np.abs(values[0]-values[1]).mean() / max(estimate.mean(), 1e-12)
        rho = safe_rho(*values)
        ok = bool(relative <= settings["analytic_relative_tolerance"] and baseline.min() > -1e-10) if rigorous_gaussian else bool(
            rho >= settings["min_spearman"] and relative <= settings["max_relative_l1"] and baseline.min() >= 0
        )
        attempts.append(squared)
        details.append(dict(method=method, budget=budget, spearman=rho, relative_l1=float(relative),
                            passed=ok, negative_stream_squares=int((squared < 0).sum()),
                            negative_reference_squares=int((baseline < 0).sum()),
                            mean_half_difference=float(half_diff.mean()),
                            max_half_difference=float(half_diff.max())))
        if ok:
            break
    return estimate, values, half_diff, np.stack(attempts), details
