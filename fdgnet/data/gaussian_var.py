"""Gaussian VAR generator with optional smooth nonstationarity."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from fdgnet.data.base_generator import (
    BaseOracleGenerator,
    ContextBatch,
    build_correlation_matrix,
    make_var_matrices,
    stabilize_var_matrices,
)


class GaussianVARGenerator(BaseOracleGenerator):
    """Multivariate Gaussian VAR(p) with optional sinusoidal drift in dynamics."""

    name = "gaussian_var"

    def __init__(
        self,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        burn_in: int = 120,
        base_seed: int = 42,
        order: int = 2,
        autocorr_strength: float = 0.65,
        coupling_strength: float = 0.25,
        noise_scale: float = 0.55,
        corr_rho: float = 0.45,
        nonstationary_delta: float = 0.25,
        condition_effect: float = 0.35,
        max_spectral_radius: float = 0.88,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            history_length=history_length,
            prediction_length=prediction_length,
            num_variables=num_variables,
            condition_dim=condition_dim,
            burn_in=burn_in,
            base_seed=base_seed,
            order=order,
            autocorr_strength=autocorr_strength,
            coupling_strength=coupling_strength,
            noise_scale=noise_scale,
            corr_rho=corr_rho,
            nonstationary_delta=nonstationary_delta,
            condition_effect=condition_effect,
            max_spectral_radius=max_spectral_radius,
            **kwargs,
        )
        self.order = int(order)
        self.autocorr_strength = float(autocorr_strength)
        self.coupling_strength = float(coupling_strength)
        self.noise_scale = float(noise_scale)
        self.corr_rho = float(corr_rho)
        self.nonstationary_delta = float(nonstationary_delta)
        self.condition_effect = float(condition_effect)
        self.max_spectral_radius = float(max_spectral_radius)

        param_rng = np.random.default_rng(self.base_seed + 11)
        self.A_base = make_var_matrices(
            dim=self.num_variables,
            order=self.order,
            autocorr_strength=self.autocorr_strength,
            coupling_strength=self.coupling_strength,
            rng=param_rng,
            max_spectral_radius=min(self.max_spectral_radius, 0.82),
        )
        self.A_drift = make_var_matrices(
            dim=self.num_variables,
            order=self.order,
            autocorr_strength=0.35,
            coupling_strength=0.35,
            rng=param_rng,
            max_spectral_radius=0.55,
        )
        self.corr_base = build_correlation_matrix(self.num_variables, self.corr_rho)
        self.cond_drift_proj = param_rng.normal(0.0, 0.45, size=(self.condition_dim, self.num_variables))
        self.cond_scale_vec = param_rng.normal(0.0, 0.40, size=(self.condition_dim,))

    def _effective_matrices(self, u: float) -> List[np.ndarray]:
        phase = float(np.sin(2.0 * np.pi * u))
        if self.nonstationary_delta == 0.0:
            return self.A_base
        mats = [
            a0 + self.nonstationary_delta * phase * a1
            for a0, a1 in zip(self.A_base, self.A_drift)
        ]
        return stabilize_var_matrices(mats, max_spectral_radius=self.max_spectral_radius)

    def _effective_noise_chol(self, condition: np.ndarray, u: float) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        scale_mod = np.exp(
            np.clip(self.condition_effect * float(np.dot(c, self.cond_scale_vec)), -0.7, 0.7)
        )
        rho_shift = 0.25 * float(np.cos(2.0 * np.pi * u)) * (1.0 if self.nonstationary_delta > 0 else 0.0)
        rho_eff = float(np.clip(self.corr_rho + rho_shift, -0.75, 0.85))
        corr = build_correlation_matrix(self.num_variables, rho_eff)
        cov = ((self.noise_scale * scale_mod) ** 2) * corr
        return np.linalg.cholesky(cov + 1e-8 * np.eye(self.num_variables))

    def _effective_drift(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        return self.condition_effect * (c @ self.cond_drift_proj)

    def _simulate_continuation(
        self,
        init_window: np.ndarray,
        condition: np.ndarray,
        u_start: float,
        steps: int,
        n_mc: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate n_mc continuations of length `steps` from init_window [p, D]."""
        p = self.order
        d = self.num_variables
        buf = np.zeros((n_mc, p + steps, d), dtype=np.float64)
        buf[:, :p, :] = init_window[None, -p:, :]
        drift = self._effective_drift(condition)
        du = 1.0 / max(self.history_length + self.prediction_length, 1)

        # Pre-draw standard normal innovations [n_mc, steps, d]
        z = rng.standard_normal(size=(n_mc, steps, d))
        for t in range(steps):
            u_t = (u_start + t * du) % 1.0
            mats = self._effective_matrices(u_t)
            chol = self._effective_noise_chol(condition, u_t)
            y_t = np.broadcast_to(drift, (n_mc, d)).copy()
            for lag, mat in enumerate(mats):
                y_t += buf[:, p + t - 1 - lag, :] @ mat.T
            y_t += z[:, t, :] @ chol.T
            buf[:, p + t, :] = y_t
        return buf[:, p:, :]

    def sample_history_contexts(
        self,
        n_samples: int,
        split: str,
        seed: int,
    ) -> ContextBatch:
        rng = self._split_rng(split, seed)
        H = self.history_length
        T = self.prediction_length
        D = self.num_variables
        q = self.condition_dim

        histories = np.zeros((n_samples, H, D), dtype=np.float32)
        conditions = rng.normal(0.0, 1.0, size=(n_samples, q)).astype(np.float32)
        time_positions = rng.uniform(0.0, 1.0, size=(n_samples, 1)).astype(np.float32)
        futures = np.zeros((n_samples, T, D), dtype=np.float32)

        du = 1.0 / max(H + T, 1)
        total_hist_steps = self.burn_in + H

        for i in range(n_samples):
            c_i = conditions[i].astype(np.float64)
            u_anchor = float(time_positions[i, 0])
            u_init = (u_anchor - total_hist_steps * du) % 1.0
            init = rng.normal(0.0, self.noise_scale, size=(self.order, D))
            hist_traj = self._simulate_continuation(
                init_window=init,
                condition=c_i,
                u_start=u_init,
                steps=total_hist_steps,
                n_mc=1,
                rng=rng,
            )[0]
            hist_window = hist_traj[-H:]
            fut_traj = self._simulate_continuation(
                init_window=hist_window[-self.order :],
                condition=c_i,
                u_start=u_anchor,
                steps=T,
                n_mc=1,
                rng=rng,
            )[0]
            histories[i] = hist_window.astype(np.float32)
            futures[i] = fut_traj.astype(np.float32)

        return ContextBatch(
            history=histories,
            condition=conditions,
            time_position=time_positions,
            future=futures,
            metadata={"generator": self.name, "split": split, "seed": seed},
        )

    def sample_future_conditional(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        time_position: float,
        n_mc: int,
        seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        hist = np.asarray(history, dtype=np.float64)
        cond = np.asarray(condition, dtype=np.float64)
        u_anchor = float(np.squeeze(time_position))
        samples = self._simulate_continuation(
            init_window=hist[-self.order :],
            condition=cond,
            u_start=u_anchor,
            steps=self.prediction_length,
            n_mc=int(n_mc),
            rng=rng,
        )
        return samples.astype(np.float32)
