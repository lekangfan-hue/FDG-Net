"""Phase D: Trajectory-level Heavy-tail Oracle separating Student-t tail heaviness and unit-variance GARCH clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
from scipy.special import gammaln
from scipy.stats import kurtosis, skew

from fdgnet.v2.oracle.history_state_oracle import default_direction_vector


@dataclass(frozen=True)
class HeavyTailOracleSpec:
    """Configuration for V2.1 Phase D Heavy-tail Oracles (student_t or garch_clustering)."""

    variant: str = "garch_clustering"  # "student_t" | "garch_clustering"
    dependency_mode: str = "joint"  # "history_only" | "condition_only" | "joint"
    history_length: int = 48
    prediction_length: int = 24
    num_variables: int = 5
    condition_dim: int = 4
    num_states: int = 3
    base_phi: float = 0.50
    condition_beta: float = 0.5
    constant_time_position: float = 0.5
    # Variant 1: variance-matched Student-t df per state
    student_dfs: Tuple[float, ...] = (4.5, 8.0, 25.0)
    # Variant 2: unit-unconditional-variance GARCH(1,1) with omega = 1 - alpha - beta
    garch_alphas: Tuple[float, ...] = (0.02, 0.14, 0.24)
    garch_betas: Tuple[float, ...] = (0.08, 0.72, 0.72)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "dependency_mode": self.dependency_mode,
            "history_length": int(self.history_length),
            "prediction_length": int(self.prediction_length),
            "num_variables": int(self.num_variables),
            "condition_dim": int(self.condition_dim),
            "num_states": int(self.num_states),
            "base_phi": float(self.base_phi),
            "condition_beta": float(self.condition_beta),
            "constant_time_position": float(self.constant_time_position),
            "student_dfs": list(self.student_dfs),
            "garch_alphas": list(self.garch_alphas),
            "garch_betas": list(self.garch_betas),
        }


class TrajectoryHeavyTailOracle:
    """Exact trajectory-level Heavy-tail & GARCH volatility-clustering Oracle with exact Bayesian posterior."""

    def __init__(self, spec: HeavyTailOracleSpec) -> None:
        if spec.variant not in ("student_t", "garch_clustering"):
            raise ValueError(f"Unknown heavy-tail variant: {spec.variant}")
        self.spec = spec
        self.D = int(spec.num_variables)
        self.H = int(spec.history_length)
        self.T = int(spec.prediction_length)
        self.q = int(spec.condition_dim)
        self.K = int(spec.num_states)
        self.phi = float(spec.base_phi)
        self.sqrt_om = float(np.sqrt(max(1.0 - self.phi * self.phi, 1e-12)))
        self.prior = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.log_prior = np.log(self.prior)
        self.v_dir = default_direction_vector(self.D)

        for df in spec.student_dfs:
            if df <= 2.0:
                raise ValueError(f"Student-t df must be > 2, got {df}")
        self.garch_omegas = []
        for a, b in zip(spec.garch_alphas, spec.garch_betas):
            if a < 0 or b < 0 or (a + b) >= 0.995:
                raise ValueError(f"GARCH stationarity violated: alpha={a}, beta={b}")
            # Exact unit unconditional variance: omega = 1 - alpha - beta => E[sigma^2] = 1
            self.garch_omegas.append(1.0 - float(a) - float(b))

    def condition_shift(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        if self.spec.dependency_mode == "history_only":
            return np.zeros(c.shape[:-1] + (self.D,), dtype=np.float64)
        return self.spec.condition_beta * np.tanh(c[..., 0:1]) * self.v_dir

    def _sample_garch_innovations(
        self,
        state: int,
        n_traj: int,
        steps: int,
        rng: np.random.Generator,
        init_sigma2: np.ndarray | None = None,
        init_eps: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        omega = self.garch_omegas[state]
        alpha = float(self.spec.garch_alphas[state])
        beta = float(self.spec.garch_betas[state])

        sigma2 = (
            np.broadcast_to(init_sigma2, (n_traj, self.D)).copy()
            if init_sigma2 is not None
            else np.ones((n_traj, self.D), dtype=np.float64)
        )
        prev_eps = (
            np.broadcast_to(init_eps, (n_traj, self.D)).copy()
            if init_eps is not None
            else rng.standard_normal(size=(n_traj, self.D))
        )
        z = rng.standard_normal(size=(n_traj, steps, self.D))
        eps_out = np.zeros((n_traj, steps, self.D), dtype=np.float64)

        for t in range(steps):
            if t > 0 or init_sigma2 is not None:
                sigma2 = omega + alpha * (prev_eps**2) + beta * sigma2
            sigma2 = np.clip(sigma2, 1e-5, 1e4)
            prev_eps = np.sqrt(sigma2) * z[:, t, :]
            eps_out[:, t, :] = prev_eps
        return eps_out, sigma2, prev_eps

    def _sample_student_innovations(
        self, state: int, n_traj: int, steps: int, rng: np.random.Generator
    ) -> np.ndarray:
        df = float(self.spec.student_dfs[state])
        z = rng.standard_normal(size=(n_traj, steps, self.D))
        w = rng.chisquare(df=df, size=(n_traj, steps, self.D))
        scale = np.sqrt((df - 2.0) / df)
        return scale * z / np.sqrt(np.maximum(w / df, 1e-12))

    def filter_garch_state(self, history: np.ndarray, state: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter conditional variance sigma^2_{2:H} strictly from observable history X_{1:H}."""
        x = np.asarray(history, dtype=np.float64)
        e = (x[1:, :] - self.phi * x[:-1, :]) / self.sqrt_om  # [H-1, D]
        omega = self.garch_omegas[state]
        alpha = float(self.spec.garch_alphas[state])
        beta = float(self.spec.garch_betas[state])

        sig2 = np.ones((e.shape[0], self.D), dtype=np.float64)
        for t in range(1, e.shape[0]):
            sig2[t] = np.clip(omega + alpha * (e[t - 1] ** 2) + beta * sig2[t - 1], 1e-5, 1e4)
        return sig2, sig2[-1].copy(), e[-1].copy()

    def sample_history(self, state: int, n_trajectories: int, rng: np.random.Generator) -> np.ndarray:
        n = int(n_trajectories)
        x = np.zeros((n, self.H, self.D), dtype=np.float64)
        x[:, 0, :] = rng.standard_normal(size=(n, self.D))
        if self.spec.variant == "student_t":
            eps = self._sample_student_innovations(state, n, self.H - 1, rng)
        else:
            # Brief burn-in for stationary GARCH clustering while preserving unit unconditional variance
            _, sig2_b, eps_b = self._sample_garch_innovations(state, n, 30, rng)
            eps, _, _ = self._sample_garch_innovations(state, n, self.H - 1, rng, init_sigma2=sig2_b, init_eps=eps_b)
        for t in range(1, self.H):
            x[:, t, :] = self.phi * x[:, t - 1, :] + self.sqrt_om * eps[:, t - 1, :]
        return x.astype(np.float32)

    def log_likelihood_history(self, histories: np.ndarray, state: int) -> np.ndarray:
        """Exact history log-likelihood log p(X | S=state) for student_t or garch_clustering."""
        x = np.asarray(histories, dtype=np.float64)
        single = x.ndim == 2
        if single:
            x = x[None, :, :]
        N, H, D = x.shape

        log_p1 = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(x[:, 0, :] ** 2, axis=-1))
        e = (x[:, 1:, :] - self.phi * x[:, :-1, :]) / self.sqrt_om  # [N, H-1, D]

        if self.spec.variant == "student_t":
            df = float(self.spec.student_dfs[state])
            sigma_s = np.sqrt((df - 2.0) / df)
            z = e / sigma_s
            const_t = (
                gammaln(0.5 * (df + 1.0))
                - gammaln(0.5 * df)
                - 0.5 * np.log(df * np.pi)
                - np.log(sigma_s * self.sqrt_om)
            )
            log_trans = np.sum(const_t - 0.5 * (df + 1.0) * np.log1p((z * z) / df), axis=(1, 2))
        else:
            omega = self.garch_omegas[state]
            alpha = float(self.spec.garch_alphas[state])
            beta = float(self.spec.garch_betas[state])
            sig2 = np.ones((N, H - 1, D), dtype=np.float64)
            for t in range(1, H - 1):
                sig2[:, t, :] = np.clip(
                    omega + alpha * (e[:, t - 1, :] ** 2) + beta * sig2[:, t - 1, :], 1e-5, 1e4
                )
            log_e = -0.5 * (np.log(2.0 * np.pi * sig2) + (e * e) / sig2)
            log_trans = np.sum(log_e - np.log(self.sqrt_om), axis=(1, 2))

        total = log_p1 + log_trans
        return total[0:1] if single else total

    def compute_posterior(self, histories: np.ndarray) -> np.ndarray:
        arr = np.asarray(histories, dtype=np.float64)
        single = arr.ndim == 2
        if single:
            arr = arr[None, :, :]
        n = arr.shape[0]
        log_joint = np.zeros((n, self.K), dtype=np.float64)
        for k in range(self.K):
            log_joint[:, k] = self.log_likelihood_history(arr, k) + self.log_prior[k]
        m_lj = np.max(log_joint, axis=1, keepdims=True)
        log_norm = m_lj + np.log(np.sum(np.exp(log_joint - m_lj), axis=1, keepdims=True))
        pi = np.exp(log_joint - log_norm)
        pi = np.clip(pi, 0.0, 1.0)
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

        pi = (
            np.asarray(posterior, dtype=np.float64)
            if posterior is not None
            else self.compute_posterior(hist)
        )
        pi = pi / np.sum(pi)
        sampled_states = rng.choice(self.K, size=int(n_mc), p=pi)

        out = np.zeros((int(n_mc), self.T, self.D), dtype=np.float64)
        last_x = hist[-1]
        for k in range(self.K):
            mask = sampled_states == k
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            if self.spec.variant == "student_t":
                eps = self._sample_student_innovations(k, cnt, self.T, rng)
            else:
                _, sig2_h, eps_h = self.filter_garch_state(hist, k)
                eps, _, _ = self._sample_garch_innovations(
                    k, cnt, self.T, rng, init_sigma2=sig2_h[None, :], init_eps=eps_h[None, :]
                )
            prev = np.broadcast_to(last_x, (cnt, self.D))
            traj = np.zeros((cnt, self.T, self.D), dtype=np.float64)
            for t in range(self.T):
                curr = self.phi * prev + self.sqrt_om * eps[:, t, :]
                traj[:, t, :] = curr
                prev = curr
            out[mask] = traj

        if self.spec.dependency_mode == "joint":
            out = out + shift[None, None, :]
        return out.astype(np.float32)

    def sample_observed_future(
        self, history: np.ndarray, condition: np.ndarray, true_state: int, rng: np.random.Generator
    ) -> np.ndarray:
        one_hot = np.zeros(self.K, dtype=np.float64)
        one_hot[int(true_state)] = 1.0
        return self.sample_future_conditional(
            history, condition, n_mc=1, seed=int(rng.integers(0, 2**31 - 1)), posterior=one_hot
        )[0]


def compute_heavy_tail_diagnostics(oracle: TrajectoryHeavyTailOracle, n_per_state: int = 120, seed: int = 42) -> Dict[str, Any]:
    """Comprehensive heavy-tail & clustering stats: mean, var, ACF, skew, kurt, q95/q99, exceedance, burst duration."""
    rng = np.random.default_rng(seed)
    per_state: Dict[str, Any] = {}
    all_h, all_s = [], []

    for k in range(oracle.K):
        h = oracle.sample_history(k, n_per_state, rng)  # [N, H, D]
        all_h.append(h)
        all_s.append(np.full(n_per_state, k, dtype=np.int64))
        e = (h[:, 1:, :] - oracle.phi * h[:, :-1, :]) / oracle.sqrt_om
        ef = e.ravel()

        # Squared innovation lag-1 autocorrelation (volatility clustering signature)
        sq = e * e
        sq_ac1 = float(np.mean([np.corrcoef(sq[:, :-1, d].ravel(), sq[:, 1:, d].ravel())[0, 1] for d in range(oracle.D)]))

        # Extreme event burst duration: mean consecutive run length of |e_t| > 1.5
        exc = np.abs(e) > 1.5
        run_lengths = []
        for i in range(exc.shape[0]):
            for d in range(exc.shape[2]):
                run = 0
                for flag in exc[i, :, d]:
                    if flag:
                        run += 1
                    elif run > 0:
                        run_lengths.append(run)
                        run = 0
                if run > 0:
                    run_lengths.append(run)

        per_state[f"state_{k}"] = {
            "marginal_mean": float(np.mean(h)),
            "marginal_var": float(np.var(h)),
            "innov_var": float(np.var(ef)),
            "lag1_autocorr": float(np.mean([np.corrcoef(h[:, :-1, d].ravel(), h[:, 1:, d].ravel())[0, 1] for d in range(oracle.D)])),
            "sq_innov_lag1_autocorr": sq_ac1,
            "innov_skewness": float(skew(ef)),
            "innov_excess_kurtosis": float(kurtosis(ef, fisher=True)),
            "innov_abs_q95": float(np.quantile(np.abs(ef), 0.95)),
            "innov_abs_q99": float(np.quantile(np.abs(ef), 0.99)),
            "innov_exceed_2.5": float(np.mean(np.abs(ef) > 2.5)),
            "extreme_burst_mean_duration": float(np.mean(run_lengths)) if run_lengths else 0.0,
        }

    from fdgnet.v2.oracle.oracle_metrics import compute_posterior_diagnostics

    histories = np.concatenate(all_h, axis=0)
    states = np.concatenate(all_s, axis=0)
    post = oracle.compute_posterior(histories)
    return {
        "variant": oracle.spec.variant,
        "per_state": per_state,
        "posterior_diagnostics": compute_posterior_diagnostics(post, states, num_states=oracle.K),
    }

