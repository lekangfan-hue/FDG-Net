"""History-Conditioned Oracle defining latent states S in {0, 1, 2}, 4 mechanisms, and 3 dependency modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.special import gammaln


VALID_MODES = ("history_only", "condition_only", "joint")
VALID_MECHANISMS = ("temporal", "coupling", "heavy_tail", "multimodal")


def build_equicorrelation_matrix(dim: int, rho: float) -> np.ndarray:
    """Build strictly positive-definite equicorrelation matrix R_s = (1 - rho) I + rho 1 1^T."""
    lower_bound = -1.0 / max(dim - 1, 1)
    if not (lower_bound < rho < 1.0):
        raise ValueError(
            f"Equicorrelation rho={rho} violates positive-definiteness for D={dim} "
            f"(must satisfy {lower_bound:.4f} < rho < 1.0)."
        )
    corr = np.full((dim, dim), float(rho), dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() <= 1e-6:
        raise ValueError(f"Correlation matrix not strictly PD (min eigval={eigvals.min():.6e}).")
    return corr


def default_direction_vector(dim: int) -> np.ndarray:
    """Fixed unit-norm direction vector v in R^D for condition shift mu(C) = beta * tanh(C_1) * v."""
    raw = np.array([1.0 if d % 2 == 0 else -1.0 for d in range(dim)], dtype=np.float64)
    return raw / np.linalg.norm(raw)


@dataclass(frozen=True)
class OracleSpec:
    """Immutable specification of a V2 History-Conditioned Oracle."""

    mechanism: str = "temporal"
    dependency_mode: str = "joint"
    history_length: int = 48
    prediction_length: int = 24
    num_variables: int = 5
    condition_dim: int = 4
    num_states: int = 3
    condition_beta: float = 0.5
    condition_only_phi: float = 0.50
    base_phi: float = 0.50
    temporal_phis: Tuple[float, ...] = (0.15, 0.50, 0.82)
    coupling_rhos: Tuple[float, ...] = (-0.18, 0.10, 0.65)
    heavy_tail_dfs: Tuple[float, ...] = (4.5, 8.0, 25.0)
    multimodal_alphas: Tuple[float, ...] = (0.0, 0.65, 0.85)
    constant_time_position: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mechanism": self.mechanism,
            "dependency_mode": self.dependency_mode,
            "history_length": int(self.history_length),
            "prediction_length": int(self.prediction_length),
            "num_variables": int(self.num_variables),
            "condition_dim": int(self.condition_dim),
            "num_states": int(self.num_states),
            "condition_beta": float(self.condition_beta),
            "condition_only_phi": float(self.condition_only_phi),
            "base_phi": float(self.base_phi),
            "temporal_phis": list(self.temporal_phis),
            "coupling_rhos": list(self.coupling_rhos),
            "heavy_tail_dfs": list(self.heavy_tail_dfs),
            "multimodal_alphas": list(self.multimodal_alphas),
            "constant_time_position": float(self.constant_time_position),
        }


class HistoryStateOracle:
    """Exact probabilistic Oracle with latent state S, exact history likelihood, and 3 dependency modes."""

    def __init__(self, spec: OracleSpec) -> None:
        if spec.mechanism not in VALID_MECHANISMS:
            raise ValueError(f"Unknown mechanism '{spec.mechanism}'. Valid: {VALID_MECHANISMS}")
        if spec.dependency_mode not in VALID_MODES:
            raise ValueError(f"Unknown mode '{spec.dependency_mode}'. Valid: {VALID_MODES}")
        if spec.num_states != 3:
            raise ValueError(f"V2 requires 3 latent states, got {spec.num_states}")

        self.spec = spec
        self.D = int(spec.num_variables)
        self.H = int(spec.history_length)
        self.T = int(spec.prediction_length)
        self.q = int(spec.condition_dim)
        self.K = int(spec.num_states)
        self.prior = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.log_prior = np.log(self.prior)
        self.v_dir = default_direction_vector(self.D)

        # Precompute coupling Cholesky factors and validate strict PD
        self.coupling_corrs = [
            build_equicorrelation_matrix(self.D, rho) for rho in spec.coupling_rhos
        ]
        self.coupling_chols = [np.linalg.cholesky(R) for R in self.coupling_corrs]
        self.coupling_log_det_chol = [
            float(np.sum(np.log(np.diag(L)))) for L in self.coupling_chols
        ]

        # Validate heavy-tail df > 2
        for df in spec.heavy_tail_dfs:
            if df <= 2.0:
                raise ValueError(f"heavy_tail df must be > 2 for finite variance, got {df}")
        # Validate multimodal alpha in [0, 1)
        for alpha in spec.multimodal_alphas:
            if not (0.0 <= alpha < 1.0):
                raise ValueError(f"multimodal alpha must be in [0, 1), got {alpha}")

    def condition_shift(self, condition: np.ndarray) -> np.ndarray:
        """Compute mu(C) = beta * tanh(C_1) * v for [..., q] -> [..., D]."""
        c = np.asarray(condition, dtype=np.float64)
        if self.spec.dependency_mode == "history_only":
            return np.zeros(c.shape[:-1] + (self.D,), dtype=np.float64)
        c1 = c[..., 0:1]  # [..., 1]
        return self.spec.condition_beta * np.tanh(c1) * self.v_dir

    def analytic_condition_only_w1(
        self,
        conditions: np.ndarray,
        scales: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact analytic W1(P_C, P_{C'}) = ||(mu(C) - mu(C')) / s||_2 / sqrt(D) for Condition-only."""
        mu = self.condition_shift(conditions)  # [N, D]
        if scales is not None:
            s = np.maximum(np.asarray(scales, dtype=np.float64), 1e-6)
            mu = mu / s[None, :]
        diff = mu[:, None, :] - mu[None, :, :]  # [N, N, D]
        dist = np.sqrt(np.mean(diff * diff, axis=-1))
        np.fill_diagonal(dist, 0.0)
        return dist.astype(np.float32)

    def _state_phi(self, state: int) -> float:
        if self.spec.mechanism == "temporal":
            return float(self.spec.temporal_phis[state])
        return float(self.spec.base_phi)

    def _sample_unit_innovations(
        self,
        state: int,
        shape_prefix: Tuple[int, ...],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw unit-marginal-variance innovations eps of shape (*shape_prefix, D) for state s."""
        mech = self.spec.mechanism
        d = self.D
        if mech == "temporal":
            return rng.standard_normal(size=shape_prefix + (d,))

        if mech == "coupling":
            z = rng.standard_normal(size=shape_prefix + (d,))
            return z @ self.coupling_chols[state].T

        if mech == "heavy_tail":
            df = float(self.spec.heavy_tail_dfs[state])
            # Per-variable independent variance-matched Student-t innovations
            z = rng.standard_normal(size=shape_prefix + (d,))
            chi2 = rng.chisquare(df=df, size=shape_prefix + (d,))
            scale = np.sqrt((df - 2.0) / df)
            return scale * z / np.sqrt(np.maximum(chi2 / df, 1e-12))

        if mech == "multimodal":
            alpha = float(self.spec.multimodal_alphas[state])
            z = rng.standard_normal(size=shape_prefix + (d,))
            if alpha == 0.0:
                return z
            # Independent sign per (sample, time, variable) to prevent unintended cross-variable coupling
            signs = rng.choice([-1.0, 1.0], size=shape_prefix + (d,))
            return alpha * signs + np.sqrt(1.0 - alpha * alpha) * z

        raise ValueError(f"Unsupported mechanism: {mech}")

    def sample_history(
        self,
        state: int,
        n_trajectories: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample [n_trajectories, H, D] histories X ~ p(X | S=state) with X_1 ~ N(0, I) indep of S."""
        n = int(n_trajectories)
        H, D = self.H, self.D
        phi = self._state_phi(state)
        innov_scale = np.sqrt(max(1.0 - phi * phi, 1e-12))

        x = np.zeros((n, H, D), dtype=np.float64)
        # X_1 ~ N(0, I) strictly independent of S
        x[:, 0, :] = rng.standard_normal(size=(n, D))
        eps = self._sample_unit_innovations(state, (n, H - 1), rng)
        for t in range(1, H):
            x[:, t, :] = phi * x[:, t - 1, :] + innov_scale * eps[:, t - 1, :]
        return x.astype(np.float32)

    def simulate_state_future(
        self,
        last_history: np.ndarray,
        state: int,
        n_mc: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate Z_{1:T} [n_mc, T, D] continuing from last_history [D] under latent state S=state."""
        T, D = self.T, self.D
        phi = self._state_phi(state)
        innov_scale = np.sqrt(max(1.0 - phi * phi, 1e-12))

        z_out = np.zeros((n_mc, T, D), dtype=np.float64)
        eps = self._sample_unit_innovations(state, (n_mc, T), rng)
        prev = np.broadcast_to(np.asarray(last_history, dtype=np.float64), (n_mc, D))
        for t in range(T):
            curr = phi * prev + innov_scale * eps[:, t, :]
            z_out[:, t, :] = curr
            prev = curr
        return z_out

    def simulate_independent_future(
        self,
        n_mc: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate state- and history-independent base future Z^{ind}_{1:T} [n_mc, T, D] for Condition-only."""
        T, D = self.T, self.D
        phi = float(self.spec.condition_only_phi)
        innov_scale = np.sqrt(max(1.0 - phi * phi, 1e-12))

        z_out = np.zeros((n_mc, T, D), dtype=np.float64)
        # Stationary initialization completely independent of X and S
        prev = rng.standard_normal(size=(n_mc, D))
        eps = rng.standard_normal(size=(n_mc, T, D))
        for t in range(T):
            curr = phi * prev + innov_scale * eps[:, t, :]
            z_out[:, t, :] = curr
            prev = curr
        return z_out

    def log_likelihood_history(self, histories: np.ndarray, state: int) -> np.ndarray:
        """Compute exact log p(X | S=state) for a batch of histories [N, H, D] -> [N]."""
        x = np.asarray(histories, dtype=np.float64)
        single = x.ndim == 2
        if single:
            x = x[None, :, :]
        N, H, D = x.shape

        # Initial step X_1 ~ N(0, I_D) (independent of S)
        log_p1 = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(x[:, 0, :] ** 2, axis=-1))

        phi = self._state_phi(state)
        one_minus_phi2 = max(1.0 - phi * phi, 1e-12)
        sqrt_om = np.sqrt(one_minus_phi2)
        # Innovations res_t = X_t - phi * X_{t-1}, standardized e_t = res_t / sqrt(1 - phi^2)
        res = x[:, 1:, :] - phi * x[:, :-1, :]  # [N, H-1, D]
        e = res / sqrt_om  # [N, H-1, D]

        mech = self.spec.mechanism
        if mech == "temporal":
            log_trans = -0.5 * (
                (H - 1) * D * np.log(2.0 * np.pi * one_minus_phi2)
                + np.sum(e * e, axis=(1, 2))
            )

        elif mech == "coupling":
            L = self.coupling_chols[state]  # [D, D]
            log_det_L = self.coupling_log_det_chol[state]
            # Solve L @ u = e^T for all N*(H-1) steps
            e_flat = e.reshape(-1, D).T  # [D, N*(H-1)]
            u_flat = np.linalg.solve(L, e_flat)
            quad = np.sum(u_flat * u_flat, axis=0).reshape(N, H - 1).sum(axis=1)
            log_trans = (
                -0.5 * (H - 1) * D * np.log(2.0 * np.pi * one_minus_phi2)
                - (H - 1) * log_det_L
                - 0.5 * quad
            )

        elif mech == "heavy_tail":
            df = float(self.spec.heavy_tail_dfs[state])
            sigma_s = np.sqrt((df - 2.0) / df)
            z = e / sigma_s  # standard Student-t(df)
            const_t = (
                gammaln(0.5 * (df + 1.0))
                - gammaln(0.5 * df)
                - 0.5 * np.log(df * np.pi)
                - np.log(sigma_s * sqrt_om)
            )
            log_pdf = const_t - 0.5 * (df + 1.0) * np.log1p((z * z) / df)
            log_trans = np.sum(log_pdf, axis=(1, 2))

        elif mech == "multimodal":
            alpha = float(self.spec.multimodal_alphas[state])
            s_var = max(1.0 - alpha * alpha, 1e-12)
            log_norm_const = -0.5 * np.log(2.0 * np.pi * s_var)
            if alpha == 0.0:
                log_e = log_norm_const - 0.5 * (e * e) / s_var
            else:
                lp_pos = log_norm_const - 0.5 * ((e - alpha) ** 2) / s_var
                lp_neg = log_norm_const - 0.5 * ((e + alpha) ** 2) / s_var
                log_e = np.log(0.5) + np.logaddexp(lp_pos, lp_neg)
            # Jacobian from e_t = (X_t - phi X_{t-1}) / sqrt(1 - phi^2)
            log_pdf = log_e - 0.5 * np.log(one_minus_phi2)
            log_trans = np.sum(log_pdf, axis=(1, 2))

        else:
            raise ValueError(f"Unsupported mechanism: {mech}")

        total = log_p1 + log_trans
        return total[0:1] if single else total

    def sample_observed_future(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        true_state: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw one observed future trajectory Y [T, D] from the true data-generating process."""
        mode = self.spec.dependency_mode
        shift = self.condition_shift(condition)  # [D]
        if mode == "condition_only":
            z = self.simulate_independent_future(n_mc=1, rng=rng)[0]
            return (z + shift[None, :]).astype(np.float32)
        z = self.simulate_state_future(history[-1], state=int(true_state), n_mc=1, rng=rng)[0]
        if mode == "history_only":
            return z.astype(np.float32)
        return (z + shift[None, :]).astype(np.float32)
