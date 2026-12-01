"""Student-t VAR generator with variance-matched heavy tails across degrees of freedom."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

from fdgnet.data.base_generator import (
    BaseOracleGenerator,
    ContextBatch,
    build_correlation_matrix,
    make_var_matrices,
)


class StudentTVARGenerator(BaseOracleGenerator):
    """Multivariate Student-t VAR(p) preserving covariance across nu in {3, 5, 8}."""

    name = "student_var"

    def __init__(
        self,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        burn_in: int = 120,
        base_seed: int = 42,
        order: int = 2,
        autocorr_strength: float = 0.55,
        coupling_strength: float = 0.22,
        noise_scale: float = 0.65,
        corr_rho: float = 0.40,
        df_choices: Sequence[float] = (3.0, 5.0, 8.0),
        fixed_df: Optional[float] = None,
        condition_controls_df: bool = True,
        condition_effect: float = 0.15,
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
            noise_scale=noise_scale,
            corr_rho=corr_rho,
            df_choices=list(df_choices),
            fixed_df=fixed_df,
            condition_controls_df=condition_controls_df,
            condition_effect=condition_effect,
            max_spectral_radius=max_spectral_radius,
            **kwargs,
        )
        self.order = int(order)
        self.autocorr_strength = float(autocorr_strength)
        self.coupling_strength = float(coupling_strength)
        self.noise_scale = float(noise_scale)
        self.corr_rho = float(corr_rho)
        self.df_choices = [float(v) for v in df_choices]
        for v in self.df_choices:
            if v <= 2.0:
                raise ValueError(f"Student-t df must be > 2 for finite covariance, got {v}")
        self.fixed_df = float(fixed_df) if fixed_df is not None else None
        if self.fixed_df is not None and self.fixed_df <= 2.0:
            raise ValueError(f"fixed_df must be > 2, got {self.fixed_df}")
        self.condition_controls_df = bool(condition_controls_df)
        self.condition_effect = float(condition_effect)
        self.max_spectral_radius = float(max_spectral_radius)

        param_rng = np.random.default_rng(self.base_seed + 23)
        self.A_mats = make_var_matrices(
            dim=self.num_variables,
            order=self.order,
            autocorr_strength=self.autocorr_strength,
            coupling_strength=self.coupling_strength,
            rng=param_rng,
            max_spectral_radius=self.max_spectral_radius,
        )
        corr = build_correlation_matrix(self.num_variables, self.corr_rho)
        self.target_cov = (self.noise_scale**2) * corr
        self.target_chol = np.linalg.cholesky(self.target_cov + 1e-8 * np.eye(self.num_variables))
        self.cond_drift_proj = param_rng.normal(0.0, 0.25, size=(self.condition_dim, self.num_variables))

    def resolve_df(self, condition: np.ndarray, time_position: float) -> float:
        """Deterministically resolve degrees of freedom nu from observable condition."""
        if self.fixed_df is not None:
            return self.fixed_df
        if self.condition_controls_df:
            # Partition standard normal c[0] into equal-probability bins across df_choices
            score = float(condition[0])
            n_c = len(self.df_choices)
            if n_c == 1:
                return self.df_choices[0]
            # Standard normal quantiles for balanced class frequencies
            from scipy.stats import norm

            u = float(norm.cdf(score))
            idx = min(int(u * n_c), n_c - 1)
            return self.df_choices[idx]
        idx = min(int(float(np.squeeze(time_position)) * len(self.df_choices)), len(self.df_choices) - 1)
        return self.df_choices[idx]

    def _sample_multivariate_t(
        self,
        shape_prefix: tuple[int, ...],
        df: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Sample variance-standardized multivariate Student-t with exact covariance target_cov.

        If Z ~ N(0, Sigma) and W ~ chi2(df), then X = Z / sqrt(W / df) has
        Cov(X) = (df / (df - 2)) * Sigma. Scaling by sqrt((df - 2) / df) matches Cov(X) = Sigma.
        """
        d = self.num_variables
        z = rng.standard_normal(size=shape_prefix + (d,))
        chi2 = rng.chisquare(df=df, size=shape_prefix + (1,))
        scale_factor = np.sqrt((df - 2.0) / df)
        t_std = scale_factor * z / np.sqrt(np.maximum(chi2 / df, 1e-12))
        return t_std @ self.target_chol.T

    def _simulate_continuation(
        self,
        init_window: np.ndarray,
        condition: np.ndarray,
        df: float,
        steps: int,
        n_mc: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        p = self.order
        d = self.num_variables
        buf = np.zeros((n_mc, p + steps, d), dtype=np.float64)
        buf[:, :p, :] = init_window[None, -p:, :]
        drift = self.condition_effect * (np.asarray(condition, dtype=np.float64) @ self.cond_drift_proj)
        eps = self._sample_multivariate_t((n_mc, steps), df=df, rng=rng)
        for t in range(steps):
            y_t = np.broadcast_to(drift, (n_mc, d)).copy()
            for lag, mat in enumerate(self.A_mats):
                y_t += buf[:, p + t - 1 - lag, :] @ mat.T
            y_t += eps[:, t, :]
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
        dfs = np.zeros((n_samples,), dtype=np.float32)

        total_hist_steps = self.burn_in + H
        for i in range(n_samples):
            c_i = conditions[i].astype(np.float64)
            u_i = float(time_positions[i, 0])
            df_i = self.resolve_df(c_i, u_i)
            dfs[i] = df_i
            init = rng.normal(0.0, self.noise_scale, size=(self.order, D))
            hist_traj = self._simulate_continuation(
                init_window=init,
                condition=c_i,
                df=df_i,
                steps=total_hist_steps,
                n_mc=1,
                rng=rng,
            )[0]
            hist_window = hist_traj[-H:]
            fut_traj = self._simulate_continuation(
                init_window=hist_window[-self.order :],
                condition=c_i,
                df=df_i,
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
            metadata={"generator": self.name, "split": split, "seed": seed, "dfs": dfs},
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
        df = self.resolve_df(cond, float(np.squeeze(time_position)))
        samples = self._simulate_continuation(
            init_window=hist[-self.order :],
            condition=cond,
            df=df,
            steps=self.prediction_length,
            n_mc=int(n_mc),
            rng=rng,
        )
        return samples.astype(np.float32)
