"""Window-aware bridge over the frozen V2.3 conditional generators."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.special import logsumexp

from fdgnet.v2_2.oracle.garch_posterior import StationaryGARCHOracle
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    RegimeSwitchingVAROracle, compute_exact_posterior, sample_posterior_mixture_futures,
)
from experiments.v2_3_finite_sample_geometry.oracle import build, role_seed


class GarchSuffixFilter(Protocol):
    """Condition across the left boundary of a suffix within a fixed generated path."""

    def state_loglik(self, histories: np.ndarray, state: int, offset: int) -> np.ndarray: ...

    def future(self, history: np.ndarray, condition: np.ndarray, offset: int, weights: np.ndarray,
               samples: int, seed: int) -> np.ndarray: ...


@dataclass(frozen=True)
class BridgeContext:
    key: tuple
    oracle: object
    history: np.ndarray
    condition: np.ndarray
    latent_state: int
    garch_suffix_filter: GarchSuffixFilter | None = None

    def suffix(self, length):
        if not 2 <= length <= len(self.history):
            raise ValueError("Window length must be within the single generated path")
        return self.history[-length:]

    def log_likelihood(self, histories, state):
        arr = np.asarray(histories)
        offset = len(self.history) - arr.shape[-2]
        if offset < 0:
            raise ValueError("Window exceeds the maximum generated history")
        if isinstance(self.oracle, StationaryGARCHOracle) and offset:
            if self.garch_suffix_filter is None:
                raise RuntimeError("GARCH suffix conditioning requires a validated joint boundary filter")
            return self.garch_suffix_filter.state_loglik(arr, state, offset)
        base = self.oracle.log_likelihood_history(arr, state)
        if isinstance(self.oracle, RegimeSwitchingVAROracle) and offset:
            # The input suffix starts after the N(0,I) initialization of the fixed AR history.
            phi = float(self.oracle.spec.phis[state])
            chol = self.oracle.chols[state]
            identity = np.eye(self.oracle.D)
            startup = phi ** (2*offset)
            actual = np.linalg.cholesky(startup*identity + (1-startup)*(chol@chol.T))
            first = np.atleast_2d(arr[..., 0, :])
            standardized = np.linalg.solve(actual, first.T).T
            correction = -np.log(np.diag(actual)).sum() - .5*((standardized**2 - first**2).sum(axis=-1))
            return base+correction
        return base

    def mixture_target(self, length, protocol):
        if protocol == "controlled":
            return compute_exact_posterior(self.oracle, self.history)
        if protocol != "conditional":
            raise ValueError(f"Unknown bridge protocol: {protocol}")
        observed = self.suffix(length)
        weights = np.array([self.log_likelihood(observed, k)[0] for k in range(self.oracle.K)]) + self.oracle.log_prior
        return np.exp(weights - logsumexp(weights))

    def future_bank(self, length, protocol, weights, max_r, repetition, *, reference):
        if protocol not in ("controlled", "conditional"):
            raise ValueError(f"Unknown bridge protocol: {protocol}")
        # Fixed-control reference and estimator can see different history; their roles stay disjoint.
        full_target = protocol == "controlled" and reference
        h = self.history if full_target else self.suffix(length)
        if reference:
            weights = self.mixture_target(length, protocol)
        stage = "reference_stream" if reference else "future_stream"
        key_length = len(h) if reference else 0
        seed = role_seed(self.key, stage, protocol, key_length, repetition)
        offset = len(self.history) - len(h)
        if isinstance(self.oracle, StationaryGARCHOracle) and offset:
            if self.garch_suffix_filter is None:
                raise RuntimeError("GARCH suffix forecasts require a validated joint boundary filter")
            return self.garch_suffix_filter.future(h, self.condition, offset, weights, max_r, seed)
        return sample_posterior_mixture_futures(self.oracle,h,self.condition,max_r,seed,posterior=weights)


def new_context(family, dimension, seed, context_id, cfg, garch_suffix_filter=None):
    oracle = build(family, dimension, dict(anchor_history_length=cfg["maximum_history"],
                                          future_horizon=cfg["future_horizon"]))
    key = ("v2.4", family, dimension, seed, context_id)
    rg = np.random.default_rng(role_seed(key, "history_stream"))
    state = int(rg.choice(oracle.K, p=oracle.prior))
    path = oracle.sample_history(state, 1, rg)[0]
    condition = rg.standard_normal(oracle.q).astype(np.float32)
    return BridgeContext(key, oracle, path, condition, state, garch_suffix_filter)


def auxiliary_roots(context, b):
    """Separate mixture uniforms from independent per-state auxiliary realizations."""
    mixture = role_seed(context.key, "auxiliary_history_stream", b, "mixture_labels")
    histories = tuple(role_seed(context.key, "auxiliary_history_stream", b, k) for k in range(context.oracle.K))
    return mixture, histories


def auxiliary_bank(context, b, max_m):
    """Draw one independent full path per candidate/state, then reuse suffixes and prefixes."""
    label_seed, state_seeds = auxiliary_roots(context, b)
    u = np.random.default_rng(label_seed).random(max_m)
    candidate = np.stack([context.oracle.sample_history(k, max_m, np.random.default_rng(seed))
                          for k,seed in enumerate(state_seeds)])
    return u,candidate


def auxiliary_likelihoods(context, bank, weights, m, length):
    u,candidate = bank
    cut = context.suffix(length).shape[0]
    if not 1 <= m <= len(u):
        raise ValueError("M exceeds the independently generated evidence bank")
    labels = np.minimum(np.searchsorted(np.cumsum(weights), u[:m], side="right"), context.oracle.K-1)
    histories = candidate[labels, np.arange(m), -cut:]
    log_lik = np.stack([context.log_likelihood(histories,k) for k in range(context.oracle.K)],axis=-1)
    return np.exp(log_lik - log_lik.max(axis=-1, keepdims=True))
