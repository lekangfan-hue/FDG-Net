"""Multivariate VAR-GARCH(1,1) generator with history-filtered volatility state."""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import numpy as np

from fdgnet.data.base_generator import (
    BaseOracleGenerator,
    ContextBatch,
    build_correlation_matrix,
    make_var_matrices,
)


def _broadcast_param(values: Sequence[float], dim: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == dim:
        return arr
    if arr.size == 1:
        return np.full(dim, float(arr[0]), dtype=np.float64)
    idx = np.arange(dim) % arr.size
    return arr[idx]


class VARGARCHGenerator(BaseOracleGenerator):
    """Multivariate VAR(p)-GARCH(1,1) with cross-variable correlation matrix R."""

    name = "var_garch"

    def __init__(
        self,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        burn_in: int = 120,
        base_seed: int = 42,
        order: int = 1,
        autocorr_strength: float = 0.50,
        coupling_strength: float = 0.20,
        corr_rho: float = 0.45,
        omega: Sequence[float] = (0.06, 0.08, 0.10, 0.07, 0.09),
        alpha: Sequence[float] = (0.16, 0.20, 0.14, 0.22, 0.18),
        beta: Sequence[float] = (0.74, 0.70, 0.78, 0.68, 0.72),
        condition_vol_scale: float = 0.40,
        max_spectral_radius: float = 0.85,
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
            corr_rho=corr_rho,
            omega=list(omega),
            alpha=list(alpha),
            beta=list(beta),
            condition_vol_scale=condition_vol_scale,
            max_spectral_radius=max_spectral_radius,
            **kwargs,
        )
        self.order = int(order)
        self.autocorr_strength = float(autocorr_strength)
        self.coupling_strength = float(coupling_strength)
        self.corr_rho = float(corr_rho)
        self.omega = _broadcast_param(omega, self.num_variables)
        self.alpha = _broadcast_param(alpha, self.num_variables)
        self.beta = _broadcast_param(beta, self.num_variables)
        if np.any(self.omega <= 0) or np.any(self.alpha < 0) or np.any(self.beta < 0):
            raise ValueError("GARCH parameters must satisfy omega > 0, alpha >= 0, beta >= 0")
        if np.any(self.alpha + self.beta >= 0.995):
            raise ValueError("GARCH parameters must satisfy alpha_d + beta_d < 1")

        self.condition_vol_scale = float(condition_vol_scale)
        self.max_spectral_radius = float(max_spectral_radius)

        param_rng = np.random.default_rng(self.base_seed + 53)
        self.A_mats = make_var_matrices(
            dim=self.num_variables,
            order=self.order,
            autocorr_strength=self.autocorr_strength,
            coupling_strength=self.coupling_strength,
            rng=param_rng,
            max_spectral_radius=self.max_spectral_radius,
        )
        self.corr_R = build_correlation_matrix(self.num_variables, self.corr_rho)
        self.L_corr = np.linalg.cholesky(self.corr_R + 1e-8 * np.eye(self.num_variables))
        self.cond_vol_proj = param_rng.normal(0.0, 0.55, size=(self.condition_dim, self.num_variables))

    def _effective_omega(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        mod = np.exp(np.clip(self.condition_vol_scale * (c @ self.cond_vol_proj), -0.9, 0.9))
        return self.omega * mod

    def filter_history_volatility(
        self, history: np.ndarray, condition: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute conditional variance h_t strictly from observable history X_{1:H}.

        Returns:
            h_series: [H, D] filtered conditional variances
            h_last: [D] conditional variance at step H-1
            eps_last: [D] innovation residual at step H-1
        """
        hist = np.asarray(history, dtype=np.float64)
        H, D = hist.shape
        p = self.order
        omega_eff = self._effective_omega(condition)
        uncond_h = omega_eff / np.maximum(1.0 - self.alpha - self.beta, 1e-3)

        h_series = np.zeros((H, D), dtype=np.float64)
        eps_series = np.zeros((H, D), dtype=np.float64)
        h_series[:p] = uncond_h[None, :]

        for t in range(p, H):
            pred = np.zeros(D, dtype=np.float64)
            for lag, mat in enumerate(self.A_mats):
                pred += mat @ hist[t - 1 - lag]
            eps_t = hist[t] - pred
            eps_series[t] = eps_t
            if t == p:
                h_series[t] = uncond_h
            else:
                h_series[t] = (
                    omega_eff
                    + self.alpha * (eps_series[t - 1] ** 2)
                    + self.beta * h_series[t - 1]
                )
            h_series[t] = np.clip(h_series[t], 1e-5, 1e4)

        return h_series, h_series[-1].copy(), eps_series[-1].copy()

    def _simulate_garch_continuation(
        self,
        init_window: np.ndarray,
        h_prev: np.ndarray,
        eps_prev: np.ndarray,
        condition: np.ndarray,
        steps: int,
        n_mc: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.order
        d = self.num_variables
        omega_eff = self._effective_omega(condition)

        buf = np.zeros((n_mc, p + steps, d), dtype=np.float64)
        buf[:, :p, :] = init_window[None, -p:, :]
        h_curr = np.broadcast_to(h_prev, (n_mc, d)).copy()
        eps_curr = np.broadcast_to(eps_prev, (n_mc, d)).copy()

        z = rng.standard_normal(size=(n_mc, steps, d))
        corr_z = z @ self.L_corr.T

        for t in range(steps):
            h_curr = omega_eff[None, :] + self.alpha[None, :] * (eps_curr**2) + self.beta[None, :] * h_curr
            h_curr = np.clip(h_curr, 1e-5, 1e4)
            eps_curr = np.sqrt(h_curr) * corr_z[:, t, :]
            y_t = eps_curr.copy()
            for lag, mat in enumerate(self.A_mats):
                y_t += buf[:, p + t - 1 - lag, :] @ mat.T
            buf[:, p + t, :] = y_t

        return buf[:, p:, :], h_curr, eps_curr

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
        filtered_vols = np.zeros((n_samples, D), dtype=np.float32)

        total_hist_steps = self.burn_in + H
        p = self.order

        for i in range(n_samples):
            c_i = conditions[i].astype(np.float64)
            omega_eff = self._effective_omega(c_i)
            uncond_h = omega_eff / np.maximum(1.0 - self.alpha - self.beta, 1e-3)
            init = rng.normal(0.0, np.sqrt(uncond_h), size=(p, D))
            eps0 = rng.normal(0.0, np.sqrt(uncond_h), size=(D,))

            hist_traj, h_end, eps_end = self._simulate_garch_continuation(
                init_window=init,
                h_prev=uncond_h,
                eps_prev=eps0,
                condition=c_i,
                steps=total_hist_steps,
                n_mc=1,
                rng=rng,
            )
            hist_window = hist_traj[0, -H:]
            fut_traj, _, _ = self._simulate_garch_continuation(
                init_window=hist_window[-p:],
                h_prev=h_end[0],
                eps_prev=eps_end[0],
                condition=c_i,
                steps=T,
                n_mc=1,
                rng=rng,
            )
            _, h_filt_last, _ = self.filter_history_volatility(hist_window, c_i)
            histories[i] = hist_window.astype(np.float32)
            futures[i] = fut_traj[0].astype(np.float32)
            filtered_vols[i] = np.sqrt(h_filt_last).astype(np.float32)

        return ContextBatch(
            history=histories,
            condition=conditions,
            time_position=time_positions,
            future=futures,
            metadata={
                "generator": self.name,
                "split": split,
                "seed": seed,
                "filtered_volatility": filtered_vols,
            },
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
        # Strictly history-filtered volatility state (zero future leakage)
        _, h_last, eps_last = self.filter_history_volatility(hist, cond)
        samples, _, _ = self._simulate_garch_continuation(
            init_window=hist[-self.order :],
            h_prev=h_last,
            eps_prev=eps_last,
            condition=cond,
            steps=self.prediction_length,
            n_mc=int(n_mc),
            rng=rng,
        )
        return samples.astype(np.float32)
