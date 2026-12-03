"""Phase D2: Trajectory-level Moment-Matched Multimodal Oracle (exact 1st & 2nd moment matching across modes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from fdgnet.v2.oracle.history_state_oracle import default_direction_vector


@dataclass(frozen=True)
class TrajectoryMultimodalSpec:
    """Configuration for trajectory-level coherent Multimodal Oracle with exact E[Y] and Cov(Y) matching."""

    variant: str = "moment_matched_bimodal"  # "moment_matched_bimodal" | "three_mode_mixture"
    dependency_mode: str = "joint"
    history_length: int = 48
    prediction_length: int = 24
    num_variables: int = 5
    condition_dim: int = 4
    num_states: int = 3
    condition_beta: float = 0.5
    constant_time_position: float = 0.5
    # Observable history state signature (identifies latent state S from X)
    history_phis: Tuple[float, ...] = (0.15, 0.50, 0.82)
    # Future trajectory covariance AR(1) smoothness parameter
    future_cov_phi: float = 0.85
    # Mode separation fraction gamma_s in [0, 0.96): m_s = gamma_s * m_unit with m_unit^T Sigma^{-1} m_unit = 1
    # Guarantees Cov(Y) = (Sigma - m_s m_s^T) + m_s m_s^T == Sigma IDENTICALLY for all states!
    mode_separations: Tuple[float, ...] = (0.0, 0.72, 0.94)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "dependency_mode": self.dependency_mode,
            "history_length": int(self.history_length),
            "prediction_length": int(self.prediction_length),
            "num_variables": int(self.num_variables),
            "condition_dim": int(self.condition_dim),
            "num_states": int(self.num_states),
            "condition_beta": float(self.condition_beta),
            "constant_time_position": float(self.constant_time_position),
            "history_phis": list(self.history_phis),
            "future_cov_phi": float(self.future_cov_phi),
            "mode_separations": list(self.mode_separations),
        }


class TrajectoryMultimodalOracle:
    """Trajectory-level Multimodal Oracle where latent mode M is shared coherently across the entire future horizon.

    For `moment_matched_bimodal`:
      P_s(Z_{1:T}) = 0.5 * N(+m_s, Sigma - m_s m_s^T) + 0.5 * N(-m_s, Sigma - m_s m_s^T)
    Satisfies EXACT E[Z] = 0 and EXACT Cov(Z) = Sigma for all states s in {0, 1, 2}!
    """

    def __init__(self, spec: TrajectoryMultimodalSpec) -> None:
        if spec.variant not in ("moment_matched_bimodal", "three_mode_mixture"):
            raise ValueError(f"Unknown multimodal variant: {spec.variant}")
        self.spec = spec
        self.D = int(spec.num_variables)
        self.H = int(spec.history_length)
        self.T = int(spec.prediction_length)
        self.TD = self.T * self.D
        self.q = int(spec.condition_dim)
        self.K = int(spec.num_states)
        self.prior = np.full(self.K, 1.0 / self.K, dtype=np.float64)
        self.log_prior = np.log(self.prior)
        self.v_dir = default_direction_vector(self.D)

        # Build temporally smooth, strictly PD trajectory covariance Sigma [TD, TD]
        idx = np.arange(self.T)
        time_cov = float(spec.future_cov_phi) ** np.abs(idx[:, None] - idx[None, :])  # [T, T]
        var_cov = np.eye(self.D, dtype=np.float64)
        self.sigma_full = np.kron(time_cov, var_cov).astype(np.float64)  # [TD, TD]

        # Align trajectory mode vector with leading eigenvector of time_cov (maximizes Euclidean mode separation
        # while maintaining EXACT E[Y]=0 and EXACT Cov(Y)=Sigma across all states!)
        eigvals, eigvecs = np.linalg.eigh(time_cov)
        lead_t = eigvecs[:, -1]
        if lead_t.sum() < 0:
            lead_t = -lead_t
        sign_pattern = np.array([1.0 if d % 2 == 0 else -1.0 for d in range(self.D)], dtype=np.float64)
        sign_pattern = sign_pattern / np.linalg.norm(sign_pattern)
        m_raw = np.outer(lead_t, sign_pattern).reshape(self.TD)

        # Normalize m_unit so m_unit^T Sigma^{-1} m_unit == 1.0 (equivalently m_unit = sqrt(lambda_max) * v_lead)
        sigma_inv_m = np.linalg.solve(self.sigma_full, m_raw)
        mahal_norm = float(np.sqrt(np.dot(m_raw, sigma_inv_m)))
        self.m_unit = (m_raw / max(mahal_norm, 1e-8)).astype(np.float64)  # [TD]
        self.fisher_dir = np.linalg.solve(self.sigma_full, self.m_unit)

        # Precompute exact Cholesky factors for each state s
        self.mode_vectors = []
        self.cond_chols = []
        for gamma in spec.mode_separations:
            g = float(gamma)
            if not (0.0 <= g < 0.98):
                raise ValueError(f"mode separation gamma must be in [0, 0.98), got {g}")
            m_s = g * self.m_unit
            cov_s = self.sigma_full - np.outer(m_s, m_s)
            eig_min = float(np.linalg.eigvalsh(cov_s).min())
            if eig_min <= 1e-6:
                raise ValueError(f"Conditional covariance not PD for gamma={g} (min eig={eig_min})")
            chol_s = np.linalg.cholesky(cov_s)
            self.mode_vectors.append(m_s)
            self.cond_chols.append(chol_s)

        # Three-mode mixture weights P(M | S) for variant == "three_mode_mixture"
        self.three_mode_weights = np.array(
            [
                [0.80, 0.10, 0.10],  # State 0: concentrated on mode 0
                [0.10, 0.80, 0.10],  # State 1: concentrated on mode 1
                [0.34, 0.33, 0.33],  # State 2: balanced 3-mode uncertainty
            ],
            dtype=np.float64,
        )
        # Three distinct smooth trajectory mode centers for 3-mode variant
        t_grid = np.linspace(0.0, np.pi, self.T)[:, None]
        self.three_mode_centers = [
            (0.85 * self.m_unit),
            (-0.85 * self.m_unit),
            (0.75 * np.sin(t_grid) * np.ones((1, self.D))).reshape(self.TD),
        ]
        self.three_mode_chol = np.linalg.cholesky(0.35 * self.sigma_full)

    def condition_shift(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        if self.spec.dependency_mode == "history_only":
            return np.zeros(c.shape[:-1] + (self.D,), dtype=np.float64)
        return self.spec.condition_beta * np.tanh(c[..., 0:1]) * self.v_dir

    def sample_history(self, state: int, n_trajectories: int, rng: np.random.Generator) -> np.ndarray:
        """Sample history X ~ p(X | S=state) with identical marginal mean 0 & variance 1."""
        n = int(n_trajectories)
        phi = float(self.spec.history_phis[state])
        sc = float(np.sqrt(max(1.0 - phi * phi, 1e-12)))
        x = np.zeros((n, self.H, self.D), dtype=np.float64)
        x[:, 0, :] = rng.standard_normal((n, self.D))
        eps = rng.standard_normal((n, self.H - 1, self.D))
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
        phi = float(self.spec.history_phis[state])
        om = max(1.0 - phi * phi, 1e-12)
        res = x[:, 1:, :] - phi * x[:, :-1, :]
        log_trans = -0.5 * ((H - 1) * D * np.log(2.0 * np.pi * om) + np.sum(res * res, axis=(1, 2)) / om)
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
        """Draw [n_mc, T, D] coherent trajectory-level multimodal futures (shared M across 1..T)."""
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
            if self.spec.variant == "moment_matched_bimodal":
                # Single coherent mode sign M in {-1, +1} per trajectory (shared across ALL T steps!)
                m_signs = rng.choice([-1.0, 1.0], size=(cnt, 1))
                z = rng.standard_normal((cnt, self.TD))
                y_flat = m_signs * self.mode_vectors[k][None, :] + z @ self.cond_chols[k].T
                out[mask] = y_flat.reshape(cnt, self.T, self.D)
            else:
                # 3-mode mixture with state-dependent weights P(M | S=k)
                modes = rng.choice(3, size=cnt, p=self.three_mode_weights[k])
                z = rng.standard_normal((cnt, self.TD)) @ self.three_mode_chol.T
                centers = np.stack([self.three_mode_centers[int(m)] for m in modes], axis=0)
                out[mask] = (centers + z).reshape(cnt, self.T, self.D)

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


def verify_moment_matching(oracle: TrajectoryMultimodalOracle, n_mc: int = 4000, seed: int = 42) -> Dict[str, Any]:
    """Verify exact 1st-moment (E[Y]=0) and 2nd-moment (Cov(Y)=Sigma) matching + trajectory mode coherence."""
    dummy_h = np.zeros((oracle.H, oracle.D), dtype=np.float32)
    dummy_c = np.zeros((oracle.q,), dtype=np.float32)
    per_state: Dict[str, Any] = {}
    covs = []

    for k in range(oracle.K):
        oh = np.zeros(oracle.K, dtype=np.float64)
        oh[k] = 1.0
        y = oracle.sample_future_conditional(dummy_h, dummy_c, n_mc=n_mc, seed=seed + k * 31, posterior=oh)
        y_flat = y.reshape(n_mc, oracle.TD).astype(np.float64)
        mean_vec = y_flat.mean(axis=0)
        cov_mat = np.cov(y_flat, rowvar=False)
        covs.append(cov_mat)

        # Projection along unit mode direction m_unit: bimodal separation & Sarle's bimodality coeff
        proj = y_flat @ oracle.m_unit
        p_std = proj / (np.std(proj) + 1e-8)
        bimod = float((np.mean(p_std**3) ** 2 + 1.0) / max(float(np.mean(p_std**4)), 1e-6))
        # Early-vs-late horizon mode coherence: corr(proj_first_half, proj_second_half)
        half = oracle.T // 2
        m_mat = oracle.m_unit.reshape(oracle.T, oracle.D)
        p_early = np.sum(y[:, :half, :] * m_mat[None, :half, :], axis=(1, 2))
        p_late = np.sum(y[:, half:, :] * m_mat[None, half:, :], axis=(1, 2))
        coherence = float(np.corrcoef(p_early, p_late)[0, 1])
        sign_agree = float(np.mean(np.sign(p_early) == np.sign(p_late)))

        per_state[f"state_{k}"] = {
            "gamma": float(oracle.spec.mode_separations[k]),
            "max_abs_mean": float(np.max(np.abs(mean_vec))),
            "cov_frobenius_err_vs_sigma": float(
                np.linalg.norm(cov_mat - oracle.sigma_full, ord="fro")
                / np.linalg.norm(oracle.sigma_full, ord="fro")
            ),
            "mode_proj_bimodality_coeff": bimod,
            "early_late_trajectory_coherence": coherence,
            "early_late_sign_agreement": sign_agree,
        }

    # Pairwise empirical covariance discrepancy between Unimodal (s0) and Strong Bimodal (s2)
    cov_diff_s0_s2 = float(
        np.linalg.norm(covs[0] - covs[2], ord="fro") / np.linalg.norm(oracle.sigma_full, ord="fro")
    )
    return {
        "variant": oracle.spec.variant,
        "n_mc": int(n_mc),
        "per_state": per_state,
        "rel_cov_diff_s0_vs_s2": cov_diff_s0_s2,
    }
