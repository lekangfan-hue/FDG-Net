"""Phase 2: Controlled Joint-Gaussian History Identifiability Oracle (H, noise, state separation).

Strictly obeys Section 6 statistical design:
1. Exact joint H x H Gaussian temporal covariance Sigma_{s, noise} per state (NEVER treats time steps as i.i.d.).
2. Scale-normalized across all noise levels and state separations (exact unit marginal variance Var(X) == 1).
3. Future conditional distribution P(Y | X=x, C=c) is ALWAYS constructed as the exact posterior mixture
   sum_s P(S=s | X=x) P(Y | S=s, C=c), NEVER substituting P(Y | S_true).
4. Future state distributions P(Y | S=s, C) remain fixed across (H, noise, separation) sweeps so changes
   in geometry strictly isolate historical identifiability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from fdgnet.v2.oracle.history_state_oracle import build_equicorrelation_matrix, default_direction_vector


@dataclass(frozen=True)
class IdentifiabilityOracleSpec:
    """Controlled specification for Phase 2 history identifiability sweeps."""

    history_length: int = 48
    prediction_length: int = 24
    num_variables: int = 5
    condition_dim: int = 4
    num_states: int = 3
    noise_level: float = 0.1         # observation noise std sigma_obs in {0.0, 0.1, 0.3, 0.5}
    state_separation: float = 1.0    # normalized separation delta in {0.25, 0.5, 1.0, 2.0}
    dependency_mode: str = "joint"
    condition_beta: float = 0.5
    constant_time_position: float = 0.5
    # Fixed future state parameters (held constant across H / noise / separation sweeps!)
    # Distinct well-separated future distributions P(Y|S=s) while history X has EXACT E[X]=0, Var(X)=1 for all s!
    future_means: Tuple[float, ...] = (-0.75, 0.0, 0.75)
    future_phis: Tuple[float, ...] = (0.20, 0.55, 0.85)
    future_rhos: Tuple[float, ...] = (0.05, 0.45, 0.80)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "history_length": int(self.history_length),
            "prediction_length": int(self.prediction_length),
            "num_variables": int(self.num_variables),
            "condition_dim": int(self.condition_dim),
            "num_states": int(self.num_states),
            "noise_level": float(self.noise_level),
            "state_separation": float(self.state_separation),
            "dependency_mode": self.dependency_mode,
            "condition_beta": float(self.condition_beta),
            "future_phis": list(self.future_phis),
            "future_rhos": list(self.future_rhos),
        }


class GaussianHistoryIdentifiabilityOracle:
    """Analytical Joint-Gaussian History Oracle with exact Cholesky log-likelihood and posterior-mixture futures."""

    def __init__(self, spec: IdentifiabilityOracleSpec) -> None:
        self.spec = spec
        self.H = int(spec.history_length)
        self.T = int(spec.prediction_length)
        self.D = int(spec.num_variables)
        self.q = int(spec.condition_dim)
        self.K = int(spec.num_states)
        self.prior = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.log_prior = np.log(self.prior)
        self.v_dir = default_direction_vector(self.D)

        # Normalized separation: controls history AR(1) persistence spread while preserving exact Var(X)=1
        # At sep=1.0 => (0.28, 0.50, 0.72); sep=0.25 => (0.445, 0.50, 0.555); sep=2.0 => (0.10, 0.50, 0.90)
        delta = min(0.22 * float(spec.state_separation), 0.40)
        self.history_phis = (0.50 - delta, 0.50, 0.50 + delta)

        # Precompute EXACT joint H x H temporal covariance & Cholesky per state under observation noise
        sigma2 = float(spec.noise_level) ** 2
        norm = 1.0 / (1.0 + sigma2)
        idx = np.arange(self.H)
        diff = np.abs(idx[:, None] - idx[None, :])

        self.hist_covs: list[np.ndarray] = []
        self.hist_chols: list[np.ndarray] = []
        self.hist_log_dets: list[float] = []
        for phi in self.history_phis:
            phi_mat = (float(phi) ** diff).astype(np.float64)
            cov = norm * (phi_mat + sigma2 * np.eye(self.H, dtype=np.float64))
            chol = np.linalg.cholesky(cov)
            log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
            self.hist_covs.append(cov)
            self.hist_chols.append(chol)
            self.hist_log_dets.append(log_det)

        # Fixed future cross-variable Cholesky factors per state
        self.future_chols = [
            np.linalg.cholesky(build_equicorrelation_matrix(self.D, rho)) for rho in spec.future_rhos
        ]

    def condition_shift(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        if self.spec.dependency_mode == "history_only":
            return np.zeros(c.shape[:-1] + (self.D,), dtype=np.float64)
        return self.spec.condition_beta * np.tanh(c[..., 0:1]) * self.v_dir

    def sample_history(self, state: int, n_trajectories: int, rng: np.random.Generator) -> np.ndarray:
        """Draw exact joint-Gaussian noisy history X ~ N(0, Sigma_{s, noise}) independently across D variables."""
        n = int(n_trajectories)
        L = self.hist_chols[int(state)]  # [H, H]
        # z: [n, D, H] -> (z @ L^T) -> transpose to [n, H, D]
        z = rng.standard_normal(size=(n, self.D, self.H))
        x = np.matmul(z, L.T).transpose(0, 2, 1)
        return x.astype(np.float32)

    def log_likelihood_history(self, histories: np.ndarray, state: int) -> np.ndarray:
        """EXACT joint multivariate Gaussian log-likelihood log P(X_{1:H} | S=state) via Cholesky solve."""
        x = np.asarray(histories, dtype=np.float64)
        single = x.ndim == 2
        if single:
            x = x[None, :, :]
        N, H, D = x.shape
        if H != self.H:
            raise ValueError(f"Expected history length {self.H}, got {H}")

        L = self.hist_chols[int(state)]  # [H, H]
        log_det = self.hist_log_dets[int(state)]

        # Solve L @ u = x for each (n, d): reshape [N, H, D] -> [H, N*D]
        rhs = x.transpose(1, 0, 2).reshape(H, N * D)
        u = np.linalg.solve(L, rhs)
        quad = np.sum(u * u, axis=0).reshape(N, D).sum(axis=1)  # [N]
        const = D * (H * np.log(2.0 * np.pi) + log_det)
        ll = -0.5 * (const + quad)
        return ll[0:1] if single else ll

    def compute_posterior(self, histories: np.ndarray) -> np.ndarray:
        """Exact analytical Bayesian posterior P(S=s | X_{1:H}) using joint Gaussian likelihood."""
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

    def _simulate_state_future(self, state: int, n_mc: int, rng: np.random.Generator) -> np.ndarray:
        phi = float(self.spec.future_phis[state])
        sc = float(np.sqrt(max(1.0 - phi * phi, 1e-12)))
        L_c = self.future_chols[state]  # [D, D]

        out = np.zeros((int(n_mc), self.T, self.D), dtype=np.float64)
        prev = rng.standard_normal(size=(int(n_mc), self.D)) @ L_c.T
        z = rng.standard_normal(size=(int(n_mc), self.T, self.D))
        eps = np.matmul(z, L_c.T)
        for t in range(self.T):
            curr = phi * prev + sc * eps[:, t, :]
            out[:, t, :] = curr
            prev = curr
        mu_s = float(self.spec.future_means[state]) * self.v_dir
        return out + mu_s[None, None, :]

    def sample_future_conditional(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        n_mc: int,
        seed: int,
        posterior: np.ndarray | None = None,
    ) -> np.ndarray:
        """Draw [n_mc, T, D] futures from the EXACT posterior mixture P(Y | X=x, C=c) = sum_s P(S=s|x) P(Y|S=s,c)."""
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
        for k in range(self.K):
            mask = sampled_states == k
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            out[mask] = self._simulate_state_future(k, cnt, rng)

        if self.spec.dependency_mode == "joint":
            out = out + shift[None, None, :]
        return out.astype(np.float32)

    def sample_observed_future(
        self, history: np.ndarray, condition: np.ndarray, true_state: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Draw 1 realized future trajectory Y from the data-generating state S_true."""
        shift = self.condition_shift(condition)
        y = self._simulate_state_future(int(true_state), 1, rng)[0]
        if self.spec.dependency_mode == "joint":
            y = y + shift[None, :]
        return y.astype(np.float32)
