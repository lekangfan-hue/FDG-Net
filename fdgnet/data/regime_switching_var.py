"""Regime-switching VAR generator with exact HMM forward-filtering posterior for Oracle sampling."""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

from fdgnet.data.base_generator import (
    BaseOracleGenerator,
    ContextBatch,
    build_correlation_matrix,
    make_var_matrices,
)


def _stationary_distribution(trans: np.ndarray) -> np.ndarray:
    """Compute stationary distribution pi satisfying pi @ P = pi."""
    eigvals, eigvecs = np.linalg.eig(trans.T)
    idx = int(np.argmin(np.abs(eigvals - 1.0)))
    vec = np.real(eigvecs[:, idx])
    vec = np.maximum(vec, 0.0)
    if np.sum(vec) <= 0:
        return np.full(trans.shape[0], 1.0 / trans.shape[0], dtype=np.float64)
    return vec / np.sum(vec)


def _log_multivariate_normal_pdf(
    residual: np.ndarray, chol: np.ndarray, log_det: float
) -> float:
    """Compute log N(residual; 0, chol @ chol.T)."""
    d = residual.shape[0]
    y = np.linalg.solve(chol, residual)
    quad = float(np.dot(y, y))
    return -0.5 * (d * np.log(2.0 * np.pi) + log_det + quad)


class RegimeSwitchingVARGenerator(BaseOracleGenerator):
    """Hidden-Markov Regime-Switching VAR with history-only HMM posterior filtering."""

    name = "regime_switching_var"

    def __init__(
        self,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        burn_in: int = 120,
        base_seed: int = 42,
        num_regimes: int = 2,
        order: int = 1,
        transition_matrix: Sequence[Sequence[float]] = ((0.92, 0.08), (0.12, 0.88)),
        regime_autocorr: Sequence[float] = (0.72, 0.30),
        regime_coupling: Sequence[float] = (0.15, 0.42),
        regime_noise_scale: Sequence[float] = (0.35, 1.05),
        regime_corr_rho: Sequence[float] = (0.25, 0.70),
        regime_drift: Sequence[float] = (0.0, 0.45),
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
            num_regimes=num_regimes,
            order=order,
            transition_matrix=[list(row) for row in transition_matrix],
            regime_autocorr=list(regime_autocorr),
            regime_coupling=list(regime_coupling),
            regime_noise_scale=list(regime_noise_scale),
            regime_corr_rho=list(regime_corr_rho),
            regime_drift=list(regime_drift),
            max_spectral_radius=max_spectral_radius,
            **kwargs,
        )
        self.num_regimes = int(num_regimes)
        self.order = int(order)
        self.max_spectral_radius = float(max_spectral_radius)

        self.trans = np.asarray(transition_matrix, dtype=np.float64)
        if self.trans.shape != (self.num_regimes, self.num_regimes):
            raise ValueError(
                f"transition_matrix must have shape {(self.num_regimes, self.num_regimes)}"
            )
        self.trans = self.trans / np.sum(self.trans, axis=1, keepdims=True)
        self.stationary = _stationary_distribution(self.trans)

        param_rng = np.random.default_rng(self.base_seed + 71)
        self.regime_A: List[List[np.ndarray]] = []
        self.regime_chols: List[np.ndarray] = []
        self.regime_log_dets: List[float] = []
        self.regime_drifts: List[np.ndarray] = []

        for k in range(self.num_regimes):
            ac = float(regime_autocorr[k % len(regime_autocorr)])
            cp = float(regime_coupling[k % len(regime_coupling)])
            ns = float(regime_noise_scale[k % len(regime_noise_scale)])
            rho = float(regime_corr_rho[k % len(regime_corr_rho)])
            dr = float(regime_drift[k % len(regime_drift)])

            mats = make_var_matrices(
                dim=self.num_variables,
                order=self.order,
                autocorr_strength=ac,
                coupling_strength=cp,
                rng=param_rng,
                max_spectral_radius=self.max_spectral_radius,
            )
            cov = (ns**2) * build_correlation_matrix(self.num_variables, rho)
            chol = np.linalg.cholesky(cov + 1e-8 * np.eye(self.num_variables))
            log_det = float(2.0 * np.sum(np.log(np.diag(chol))))
            drift_dir = np.array(
                [1.0 if d % 2 == 0 else -0.8 for d in range(self.num_variables)], dtype=np.float64
            )
            self.regime_A.append(mats)
            self.regime_chols.append(chol)
            self.regime_log_dets.append(log_det)
            self.regime_drifts.append(dr * drift_dir)

        # Observable condition modulates transition persistence slightly (observable regime context)
        self.cond_trans_vec = param_rng.normal(0.0, 0.25, size=(self.condition_dim,))

    def _effective_transition(self, condition: np.ndarray) -> np.ndarray:
        c = np.asarray(condition, dtype=np.float64)
        shift = float(np.clip(np.dot(c, self.cond_trans_vec), -0.6, 0.6))
        # Logit-shift diagonal persistence while preserving valid Markov rows
        P = self.trans.copy()
        for k in range(self.num_regimes):
            stay = float(np.clip(P[k, k], 0.05, 0.98))
            logit = np.log(stay / (1.0 - stay)) + 0.5 * shift
            new_stay = float(1.0 / (1.0 + np.exp(-logit)))
            new_stay = float(np.clip(new_stay, 0.55, 0.98))
            off_sum = max(1.0 - P[k, k], 1e-8)
            for j in range(self.num_regimes):
                if j == k:
                    P[k, j] = new_stay
                else:
                    P[k, j] = (1.0 - new_stay) * (P[k, j] / off_sum)
        return P

    def compute_regime_posterior(
        self, history: np.ndarray, condition: np.ndarray
    ) -> np.ndarray:
        """Compute exact Hamilton / HMM forward-filtering posterior P(s_H | X_{1:H}, C)."""
        hist = np.asarray(history, dtype=np.float64)
        H, D = hist.shape
        p = self.order
        K = self.num_regimes
        P = self._effective_transition(condition)
        posterior = _stationary_distribution(P).copy()

        for t in range(p, H):
            pred_prior = posterior @ P  # P(s_t = k | X_{1:t-1})
            log_lik = np.zeros(K, dtype=np.float64)
            for k in range(K):
                mean_k = self.regime_drifts[k].copy()
                for lag, mat in enumerate(self.regime_A[k]):
                    mean_k += mat @ hist[t - 1 - lag]
                res = hist[t] - mean_k
                log_lik[k] = _log_multivariate_normal_pdf(
                    res, self.regime_chols[k], self.regime_log_dets[k]
                )
            log_post = np.log(np.maximum(pred_prior, 1e-12)) + log_lik
            log_post -= np.max(log_post)
            post = np.exp(log_post)
            posterior = post / np.sum(post)
        return posterior

    def _simulate_hmm_continuation(
        self,
        init_window: np.ndarray,
        init_states: np.ndarray,
        condition: np.ndarray,
        steps: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulate n_mc trajectories evolving Markov regimes from init_states."""
        n_mc = len(init_states)
        p = self.order
        d = self.num_variables
        K = self.num_regimes
        P = self._effective_transition(condition)
        cum_P = np.cumsum(P, axis=1)

        buf = np.zeros((n_mc, p + steps, d), dtype=np.float64)
        buf[:, :p, :] = init_window[None, -p:, :]
        states = np.zeros((n_mc, steps), dtype=np.int64)
        curr_s = init_states.astype(np.int64).copy()

        z = rng.standard_normal(size=(n_mc, steps, d))
        u_draw = rng.random(size=(n_mc, steps))

        for t in range(steps):
            # Transition s_t ~ P(. | s_{t-1})
            thresholds = cum_P[curr_s]  # [n_mc, K]
            next_s = (u_draw[:, t : t + 1] > thresholds).sum(axis=1)
            next_s = np.clip(next_s, 0, K - 1)
            curr_s = next_s
            states[:, t] = curr_s

            y_t = np.zeros((n_mc, d), dtype=np.float64)
            for k in range(K):
                mask = curr_s == k
                if not np.any(mask):
                    continue
                y_k = np.broadcast_to(self.regime_drifts[k], (int(np.sum(mask)), d)).copy()
                for lag, mat in enumerate(self.regime_A[k]):
                    y_k += buf[mask, p + t - 1 - lag, :] @ mat.T
                y_k += z[mask, t, :] @ self.regime_chols[k].T
                y_t[mask] = y_k
            buf[:, p + t, :] = y_t

        return buf[:, p:, :], states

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
        p = self.order

        histories = np.zeros((n_samples, H, D), dtype=np.float32)
        conditions = rng.normal(0.0, 1.0, size=(n_samples, q)).astype(np.float32)
        time_positions = rng.uniform(0.0, 1.0, size=(n_samples, 1)).astype(np.float32)
        futures = np.zeros((n_samples, T, D), dtype=np.float32)
        true_end_states = np.zeros((n_samples,), dtype=np.int64)
        filtered_posteriors = np.zeros((n_samples, self.num_regimes), dtype=np.float32)

        total_hist_steps = self.burn_in + H
        for i in range(n_samples):
            c_i = conditions[i].astype(np.float64)
            P_i = self._effective_transition(c_i)
            stat = _stationary_distribution(P_i)
            s0 = rng.choice(self.num_regimes, size=1, p=stat)
            init = rng.normal(0.0, 0.5, size=(p, D))

            hist_traj, hist_states = self._simulate_hmm_continuation(
                init_window=init,
                init_states=s0,
                condition=c_i,
                steps=total_hist_steps,
                rng=rng,
            )
            hist_window = hist_traj[0, -H:]
            end_state = hist_states[0, -1:]
            fut_traj, _ = self._simulate_hmm_continuation(
                init_window=hist_window[-p:],
                init_states=end_state,
                condition=c_i,
                steps=T,
                rng=rng,
            )
            # Observable-only HMM posterior (stored for diagnostics; never passed to DGCE)
            post = self.compute_regime_posterior(hist_window, c_i)
            histories[i] = hist_window.astype(np.float32)
            futures[i] = fut_traj[0].astype(np.float32)
            true_end_states[i] = int(end_state[0])
            filtered_posteriors[i] = post.astype(np.float32)

        return ContextBatch(
            history=histories,
            condition=conditions,
            time_position=time_positions,
            future=futures,
            metadata={
                "generator": self.name,
                "split": split,
                "seed": seed,
                "true_end_states": true_end_states,
                "filtered_posteriors": filtered_posteriors,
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
        # Strictly observable posterior P(s_H | X_{1:H}, C); true hidden state is NOT used
        posterior = self.compute_regime_posterior(hist, cond)
        init_states = rng.choice(self.num_regimes, size=int(n_mc), p=posterior)
        samples, _ = self._simulate_hmm_continuation(
            init_window=hist[-self.order :],
            init_states=init_states,
            condition=cond,
            steps=self.prediction_length,
            rng=rng,
        )
        return samples.astype(np.float32)
