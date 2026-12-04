"""Phase A & B: Unified Oracle factory & exact posterior-mixture future trajectory sampler.

Reuses V2/V2.1/V2.2 Oracle generators cleanly (zero mutation of prior modules) and adds an exact
analytical Regime-Switching VAR(1) generator so all 7 mechanisms expose true latent parameters and
exact Bayesian posteriors P(S=s | X_i, C=c):
  1. gaussian_var           (V2 HistoryStateOracle temporal)
  2. gaussian_coupling      (V2 HistoryStateOracle coupling)
  3. student_t_var          (V2.1 TrajectoryHeavyTailOracle student_t)
  4. mixture_var            (V2.1 TrajectoryMultimodalOracle three_mode_mixture)
  5. garch                  (V2.2 StationaryGARCHOracle stationary-marginal)
  6. regime_switching_var   (V2.2.1 exact switching temporal+coupling VAR(1))
  7. moment_matched_bimodal (V2.1/V2.2 TrajectoryMultimodalOracle moment_matched_bimodal)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from fdgnet.v2.oracle.conditional_sampler import sample_future_conditional as v2_sample_future
from fdgnet.v2.oracle.history_state_oracle import (
    HistoryStateOracle,
    OracleSpec,
    build_equicorrelation_matrix,
    default_direction_vector,
)
from fdgnet.v2.oracle.state_posterior import compute_state_posterior
from fdgnet.v2_1.oracle.trajectory_heavytail import HeavyTailOracleSpec, TrajectoryHeavyTailOracle
from fdgnet.v2_1.oracle.trajectory_multimodal import TrajectoryMultimodalOracle, TrajectoryMultimodalSpec
from fdgnet.v2_2.oracle.garch_posterior import StationaryGARCHOracle


MECHANISM_NAMES: Tuple[str, ...] = (
    "gaussian_var",
    "gaussian_coupling",
    "student_t_var",
    "mixture_var",
    "garch",
    "regime_switching_var",
    "moment_matched_bimodal",
)


@dataclass(frozen=True)
class RegimeSwitchingSpec:
    """Analytical Regime-Switching VAR(1) where latent state S jointly governs persistence & cross-variable coupling
    and transitions with small Markov switching probability p_switch during the future horizon."""

    dependency_mode: str = "joint"
    history_length: int = 48
    prediction_length: int = 24
    num_variables: int = 5
    condition_dim: int = 4
    num_states: int = 3
    condition_beta: float = 0.5
    phis: Tuple[float, ...] = (0.20, 0.55, 0.85)
    rhos: Tuple[float, ...] = (0.05, 0.45, 0.80)
    p_switch: float = 0.04  # per-step symmetric Markov regime transition probability in future horizon

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mechanism": "regime_switching_var",
            "dependency_mode": self.dependency_mode,
            "history_length": int(self.history_length),
            "prediction_length": int(self.prediction_length),
            "num_variables": int(self.num_variables),
            "condition_dim": int(self.condition_dim),
            "num_states": int(self.num_states),
            "condition_beta": float(self.condition_beta),
            "phis": list(self.phis),
            "rhos": list(self.rhos),
            "p_switch": float(self.p_switch),
        }


class RegimeSwitchingVAROracle:
    """Exact analytical Regime-Switching VAR(1) with closed-form history posterior and Markov-switching futures."""

    def __init__(self, spec: RegimeSwitchingSpec) -> None:
        self.spec = spec
        self.H = int(spec.history_length)
        self.T = int(spec.prediction_length)
        self.D = int(spec.num_variables)
        self.q = int(spec.condition_dim)
        self.K = int(spec.num_states)
        self.prior = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.log_prior = np.log(self.prior)
        self.v_dir = default_direction_vector(self.D)
        self.chols = [np.linalg.cholesky(build_equicorrelation_matrix(self.D, rho)) for rho in spec.rhos]
        self.log_det_chols = [float(np.sum(np.log(np.diag(L)))) for L in self.chols]
        # Build symmetric K x K Markov transition matrix for future regime switching
        ps = float(spec.p_switch)
        off = ps / max(self.K - 1, 1)
        self.trans = np.full((self.K, self.K), off, dtype=np.float64)
        np.fill_diagonal(self.trans, 1.0 - ps)

    def condition_shift(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        if self.spec.dependency_mode == "history_only":
            return np.zeros(c.shape[:-1] + (self.D,), dtype=np.float64)
        return self.spec.condition_beta * np.tanh(c[..., 0:1]) * self.v_dir

    def sample_history(self, state: int, n_trajectories: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n_trajectories)
        phi = float(self.spec.phis[state])
        sc = float(np.sqrt(max(1.0 - phi * phi, 1e-12)))
        L = self.chols[state]
        x = np.zeros((n, self.H, self.D), dtype=np.float64)
        x[:, 0, :] = rng.standard_normal((n, self.D))
        z = rng.standard_normal((n, self.H - 1, self.D))
        eps = np.matmul(z, L.T)
        for t in range(1, self.H):
            x[:, t, :] = phi * x[:, t - 1, :] + sc * eps[:, t - 1, :]
        return x.astype(np.float32)

    def log_likelihood_history(self, histories: np.ndarray, state: int) -> np.ndarray:
        x = np.asarray(histories, dtype=np.float64)
        single = x.ndim == 2
        if single:
            x = x[None, :, :]
        N, H, D = x.shape
        log_p1 = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(x[:, 0, :] ** 2, axis=-1))
        phi = float(self.spec.phis[state])
        om = max(1.0 - phi * phi, 1e-12)
        e = (x[:, 1:, :] - phi * x[:, :-1, :]) / np.sqrt(om)
        L = self.chols[state]
        u = np.linalg.solve(L, e.reshape(-1, D).T)
        quad = np.sum(u * u, axis=0).reshape(N, H - 1).sum(axis=1)
        log_trans = -0.5 * (H - 1) * D * np.log(2.0 * np.pi * om) - (H - 1) * self.log_det_chols[state] - 0.5 * quad
        tot = log_p1 + log_trans
        return tot[0:1] if single else tot

    def compute_posterior(self, histories: np.ndarray) -> np.ndarray:
        arr = np.asarray(histories, dtype=np.float64)
        single = arr.ndim == 2
        if single:
            arr = arr[None, :, :]
        n = arr.shape[0]
        lj = np.zeros((n, self.K), dtype=np.float64)
        for k in range(self.K):
            lj[:, k] = self.log_likelihood_history(arr, k) + self.log_prior[k]
        m = np.max(lj, axis=1, keepdims=True)
        ln = m + np.log(np.sum(np.exp(lj - m), axis=1, keepdims=True))
        pi = np.clip(np.exp(lj - ln), 0.0, 1.0)
        pi = pi / np.sum(pi, axis=1, keepdims=True)
        return pi[0] if single else pi

    def sample_future_conditional(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        n_mc: int,
        seed: int,
        posterior: np.ndarray | None = None,
    ) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        hist = np.asarray(history, dtype=np.float64)
        shift = self.condition_shift(condition)
        pi = np.asarray(posterior, dtype=np.float64) if posterior is not None else self.compute_posterior(hist)
        pi = pi / np.sum(pi)
        cur_states = rng.choice(self.K, size=int(n_mc), p=pi)

        out = np.zeros((int(n_mc), self.T, self.D), dtype=np.float64)
        prev = np.broadcast_to(hist[-1], (int(n_mc), self.D)).copy()
        z_all = rng.standard_normal((int(n_mc), self.T, self.D))
        u_switch = rng.random((int(n_mc), self.T))

        for t in range(self.T):
            # Markov regime step
            if t > 0:
                cdf = np.cumsum(self.trans[cur_states], axis=1)
                cur_states = (u_switch[:, t : t + 1] > cdf).sum(axis=1)
                cur_states = np.clip(cur_states, 0, self.K - 1)
            for k in range(self.K):
                mask = cur_states == k
                if not np.any(mask):
                    continue
                phi = float(self.spec.phis[k])
                sc = float(np.sqrt(max(1.0 - phi * phi, 1e-12)))
                eps_k = z_all[mask, t, :] @ self.chols[k].T
                prev[mask] = phi * prev[mask] + sc * eps_k
            out[:, t, :] = prev

        if self.spec.dependency_mode == "joint":
            out = out + shift[None, None, :]
        return out.astype(np.float32)

    def sample_observed_future(
        self, history: np.ndarray, condition: np.ndarray, true_state: int, rng: np.random.Generator
    ) -> np.ndarray:
        oh = np.zeros(self.K, dtype=np.float64)
        oh[int(true_state)] = 1.0
        return self.sample_future_conditional(
            history, condition, n_mc=1, seed=int(rng.integers(0, 2**31 - 1)), posterior=oh
        )[0]


def build_v221_oracle(
    mechanism: str,
    dependency_mode: str = "joint",
    history_length: int = 48,
    prediction_length: int = 24,
) -> Any:
    """Factory returning an exact Oracle instance for any of the 7 V2.2.1 mechanisms."""
    if mechanism == "gaussian_var":
        return HistoryStateOracle(
            OracleSpec(
                mechanism="temporal",
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    if mechanism == "gaussian_coupling":
        return HistoryStateOracle(
            OracleSpec(
                mechanism="coupling",
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    if mechanism == "student_t_var":
        return TrajectoryHeavyTailOracle(
            HeavyTailOracleSpec(
                variant="student_t",
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    if mechanism == "mixture_var":
        return TrajectoryMultimodalOracle(
            TrajectoryMultimodalSpec(
                variant="three_mode_mixture",
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    if mechanism == "garch":
        return StationaryGARCHOracle(
            HeavyTailOracleSpec(
                variant="garch_clustering",
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    if mechanism == "regime_switching_var":
        return RegimeSwitchingVAROracle(
            RegimeSwitchingSpec(
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    if mechanism == "moment_matched_bimodal":
        return TrajectoryMultimodalOracle(
            TrajectoryMultimodalSpec(
                variant="moment_matched_bimodal",
                dependency_mode=dependency_mode,
                history_length=history_length,
                prediction_length=prediction_length,
            )
        )
    raise ValueError(f"Unknown mechanism '{mechanism}'. Expected one of {MECHANISM_NAMES}")


def compute_exact_posterior(oracle: Any, histories: np.ndarray) -> np.ndarray:
    """Compute exact Bayesian state posterior pi_is = P(S=s | X_i) strictly from observable history X."""
    if isinstance(oracle, StationaryGARCHOracle):
        pi = oracle.compute_posterior_with_method(histories, method="stationary_marginal")
    elif isinstance(oracle, HistoryStateOracle):
        pi = compute_state_posterior(oracle, histories)
    else:
        pi = oracle.compute_posterior(histories)
    return np.asarray(pi, dtype=np.float64)


def sample_posterior_mixture_futures(
    oracle: Any,
    history: np.ndarray,
    condition: np.ndarray,
    n_mc: int,
    seed: int,
    posterior: np.ndarray | None = None,
) -> np.ndarray:
    """Draw [n_mc, T, D] future trajectories strictly from posterior mixture P(Y | X_i, C=c) = sum_s pi_is P(Y | S=s, C=c).

    1. Computes exact latent state posterior pi_is = P(S=s | X_i) if not provided.
    2. Draws latent state s^{(m)} ~ Categorical(pi_i).
    3. Draws trajectory Y^{(m)} ~ P(Y | S=s^{(m)}, X_i, C=c).
    """
    pi = np.asarray(posterior, dtype=np.float64) if posterior is not None else compute_exact_posterior(oracle, history)
    pi = np.clip(pi, 0.0, 1.0)
    pi = pi / np.sum(pi)
    if isinstance(oracle, HistoryStateOracle):
        return v2_sample_future(oracle, history, condition, n_mc=int(n_mc), seed=int(seed), posterior=pi)
    return oracle.sample_future_conditional(history, condition, n_mc=int(n_mc), seed=int(seed), posterior=pi)
