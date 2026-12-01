"""Mixture VAR generator producing state-dependent multimodal future distributions."""

from __future__ import annotations

from typing import Any, List

import numpy as np

from fdgnet.data.base_generator import (
    BaseOracleGenerator,
    ContextBatch,
    build_correlation_matrix,
    make_var_matrices,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v)


class MixtureVARGenerator(BaseOracleGenerator):
    """Conditional K-component Mixture VAR: P(Y|X,C) = sum_k pi_k(X,C) P_k(Y|X,C)."""

    name = "mixture_var"

    def __init__(
        self,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        burn_in: int = 120,
        base_seed: int = 42,
        num_modes: int = 3,
        order: int = 1,
        autocorr_strength: float = 0.55,
        coupling_strength: float = 0.20,
        noise_scale: float = 0.40,
        corr_rho: float = 0.35,
        mode_drift_scale: float = 1.35,
        gate_temperature: float = 1.0,
        gate_weight_scale: float = 1.4,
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
            num_modes=num_modes,
            order=order,
            autocorr_strength=autocorr_strength,
            coupling_strength=coupling_strength,
            noise_scale=noise_scale,
            corr_rho=corr_rho,
            mode_drift_scale=mode_drift_scale,
            gate_temperature=gate_temperature,
            gate_weight_scale=gate_weight_scale,
            max_spectral_radius=max_spectral_radius,
            **kwargs,
        )
        self.num_modes = int(num_modes)
        self.order = int(order)
        self.autocorr_strength = float(autocorr_strength)
        self.coupling_strength = float(coupling_strength)
        self.noise_scale = float(noise_scale)
        self.corr_rho = float(corr_rho)
        self.mode_drift_scale = float(mode_drift_scale)
        self.gate_temperature = float(gate_temperature)
        self.gate_weight_scale = float(gate_weight_scale)
        self.max_spectral_radius = float(max_spectral_radius)

        param_rng = np.random.default_rng(self.base_seed + 37)

        # Base history VAR process
        self.A_hist = make_var_matrices(
            dim=self.num_variables,
            order=self.order,
            autocorr_strength=self.autocorr_strength,
            coupling_strength=self.coupling_strength,
            rng=param_rng,
            max_spectral_radius=self.max_spectral_radius,
        )
        hist_cov = ((self.noise_scale * 1.2) ** 2) * build_correlation_matrix(
            self.num_variables, self.corr_rho
        )
        self.hist_chol = np.linalg.cholesky(hist_cov + 1e-8 * np.eye(self.num_variables))

        # Mode-specific future dynamics (distinct VAR matrices, drifts, and covariances)
        self.mode_A: List[List[np.ndarray]] = []
        self.mode_drifts: List[np.ndarray] = []
        self.mode_chols: List[np.ndarray] = []
        for k in range(self.num_modes):
            ac_k = np.clip(self.autocorr_strength + 0.14 * (k - (self.num_modes - 1) / 2.0), 0.25, 0.80)
            cp_k = np.clip(self.coupling_strength + 0.10 * ((k % 2) * 2 - 1), 0.08, 0.45)
            mats_k = make_var_matrices(
                dim=self.num_variables,
                order=self.order,
                autocorr_strength=float(ac_k),
                coupling_strength=float(cp_k),
                rng=param_rng,
                max_spectral_radius=self.max_spectral_radius,
            )
            # Well-separated directional drifts so modes create genuine multimodal futures
            angle = 2.0 * np.pi * k / max(self.num_modes, 1)
            base_dir = np.array(
                [np.cos(angle + 0.7 * d) for d in range(self.num_variables)], dtype=np.float64
            )
            base_dir = base_dir / (np.linalg.norm(base_dir) + 1e-8)
            drift_k = self.mode_drift_scale * base_dir * np.sqrt(self.num_variables / 2.0)

            rho_k = float(np.clip(self.corr_rho + 0.18 * (k - (self.num_modes - 1) / 2.0), -0.5, 0.8))
            scale_k = self.noise_scale * (0.85 + 0.20 * k)
            cov_k = (scale_k**2) * build_correlation_matrix(self.num_variables, rho_k)
            chol_k = np.linalg.cholesky(cov_k + 1e-8 * np.eye(self.num_variables))

            self.mode_A.append(mats_k)
            self.mode_drifts.append(drift_k)
            self.mode_chols.append(chol_k)

        # Gating weights pi(X_last, C) = Softmax((W_x X_last + W_c C + b) / T)
        self.gate_W_x = param_rng.normal(
            0.0, self.gate_weight_scale / np.sqrt(self.num_variables), size=(self.num_modes, self.num_variables)
        )
        self.gate_W_c = param_rng.normal(
            0.0, 0.75 * self.gate_weight_scale / np.sqrt(max(self.condition_dim, 1)), size=(self.num_modes, self.condition_dim)
        )
        self.gate_b = np.zeros((self.num_modes,), dtype=np.float64)

    def compute_mode_weights(self, history: np.ndarray, condition: np.ndarray) -> np.ndarray:
        """Compute mixture weights pi_k(X, C) from observable history end state and condition."""
        x_last = np.asarray(history[-1], dtype=np.float64)
        c = np.asarray(condition, dtype=np.float64)
        logits = (self.gate_W_x @ x_last + self.gate_W_c @ c + self.gate_b) / max(
            self.gate_temperature, 1e-6
        )
        return _softmax(logits)

    def _simulate_mode_future(
        self,
        init_window: np.ndarray,
        mode_indices: np.ndarray,
        steps: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Simulate trajectories given sampled latent mode index for each MC draw."""
        n_mc = len(mode_indices)
        p = self.order
        d = self.num_variables
        out = np.zeros((n_mc, steps, d), dtype=np.float64)

        for k in range(self.num_modes):
            mask = mode_indices == k
            count = int(np.sum(mask))
            if count == 0:
                continue
            buf = np.zeros((count, p + steps, d), dtype=np.float64)
            buf[:, :p, :] = init_window[None, -p:, :]
            mats = self.mode_A[k]
            drift = self.mode_drifts[k]
            chol = self.mode_chols[k]
            z = rng.standard_normal(size=(count, steps, d))
            for t in range(steps):
                y_t = np.broadcast_to(drift, (count, d)).copy()
                for lag, mat in enumerate(mats):
                    y_t += buf[:, p + t - 1 - lag, :] @ mat.T
                y_t += z[:, t, :] @ chol.T
                buf[:, p + t, :] = y_t
            out[mask] = buf[:, p:, :]
        return out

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
        mode_probs_all = np.zeros((n_samples, self.num_modes), dtype=np.float32)

        total_hist_steps = self.burn_in + H
        p = self.order

        for i in range(n_samples):
            buf = np.zeros((p + total_hist_steps, D), dtype=np.float64)
            buf[:p] = rng.normal(0.0, self.noise_scale, size=(p, D))
            z = rng.standard_normal(size=(total_hist_steps, D))
            for t in range(total_hist_steps):
                y_t = np.zeros(D, dtype=np.float64)
                for lag, mat in enumerate(self.A_hist):
                    y_t += mat @ buf[p + t - 1 - lag]
                y_t += self.hist_chol @ z[t]
                buf[p + t] = y_t

            hist_window = buf[-H:]
            probs = self.compute_mode_weights(hist_window, conditions[i])
            mode_probs_all[i] = probs.astype(np.float32)
            mode_idx = rng.choice(self.num_modes, size=1, p=probs)
            fut = self._simulate_mode_future(
                init_window=hist_window[-p:],
                mode_indices=mode_idx,
                steps=T,
                rng=rng,
            )[0]
            histories[i] = hist_window.astype(np.float32)
            futures[i] = fut.astype(np.float32)

        return ContextBatch(
            history=histories,
            condition=conditions,
            time_position=time_positions,
            future=futures,
            metadata={
                "generator": self.name,
                "split": split,
                "seed": seed,
                "mode_weights": mode_probs_all,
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
        probs = self.compute_mode_weights(hist, cond)
        mode_indices = rng.choice(self.num_modes, size=int(n_mc), p=probs)
        samples = self._simulate_mode_future(
            init_window=hist[-self.order :],
            mode_indices=mode_indices,
            steps=self.prediction_length,
            rng=rng,
        )
        return samples.astype(np.float32)
