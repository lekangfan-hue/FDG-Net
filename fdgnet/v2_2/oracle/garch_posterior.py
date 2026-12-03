"""Phase 0.2: Stationary-Initial-Condition Marginal GARCH(1,1) Posterior & Particle-Filter Reference.

Fixes the V2.1 GARCH initial-condition mismatch:
- In V2.1, `sample_history` burned in GARCH(1,1) for 30 steps (so initial variance sigma_1^2 ~ pi_stat),
  while `log_likelihood_history` hardcoded sigma_1^2 = 1.0 (an approximate conditional likelihood).
- Here we provide:
  1. `marginal_log_likelihood_stationary`: integrates over the true stationary initial variance
     distribution pi_stat(sigma_1^2 | S=k) independently per variable d (exact 1D Monte Carlo
     marginalization with P stationary draws from the exact generative burn-in process).
  2. `particle_filter_log_likelihood`: sequential Monte Carlo (bootstrap particle filter) reference
     matching the exact stationary prior and returning the posterior distribution over terminal
     conditional variance sigma_H^2 | X_{1:H}, S=k.
  3. `conditional_fixed_init_log_likelihood`: explicit V2.1-style fixed-sigma_1^2=1 conditional
     approximation kept strictly for side-by-side audit comparison (never labeled exact marginal).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from fdgnet.v2_1.oracle.trajectory_heavytail import HeavyTailOracleSpec, TrajectoryHeavyTailOracle


@dataclass
class GARCHPosteriorAuditResult:
    """Side-by-side comparison of fixed-init conditional vs stationary-marginal vs particle-filter GARCH posteriors."""

    n_samples: int
    fixed_init_accuracy: float
    stationary_marginal_accuracy: float
    particle_filter_accuracy: float
    fixed_init_nll: float
    stationary_marginal_nll: float
    particle_filter_nll: float
    fixed_init_brier: float
    stationary_marginal_brier: float
    particle_filter_brier: float
    max_abs_diff_marginal_vs_pf: float
    mean_abs_diff_marginal_vs_pf: float
    mean_abs_diff_fixed_vs_marginal: float
    stationary_init_var_means: Dict[str, float]
    stationary_init_var_stds: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "fixed_init_conditional_approx": {
                "accuracy": self.fixed_init_accuracy,
                "nll": self.fixed_init_nll,
                "brier_score": self.fixed_init_brier,
            },
            "stationary_marginal_integrated": {
                "accuracy": self.stationary_marginal_accuracy,
                "nll": self.stationary_marginal_nll,
                "brier_score": self.stationary_marginal_brier,
            },
            "particle_filter_reference": {
                "accuracy": self.particle_filter_accuracy,
                "nll": self.particle_filter_nll,
                "brier_score": self.particle_filter_brier,
            },
            "discrepancies": {
                "max_abs_prob_diff_marginal_vs_pf": self.max_abs_diff_marginal_vs_pf,
                "mean_abs_prob_diff_marginal_vs_pf": self.mean_abs_diff_marginal_vs_pf,
                "mean_abs_prob_diff_fixed_vs_marginal": self.mean_abs_diff_fixed_vs_marginal,
            },
            "stationary_init_sigma2_diagnostics": {
                "means": self.stationary_init_var_means,
                "stds": self.stationary_init_var_stds,
            },
        }


class StationaryGARCHOracle(TrajectoryHeavyTailOracle):
    """GARCH(1,1) Oracle whose likelihood integrates over the exact stationary initial variance distribution."""

    def __init__(
        self,
        spec: HeavyTailOracleSpec,
        burn_in: int = 80,
        n_init_particles: int = 128,
        init_seed: int = 202601,
    ) -> None:
        if spec.variant != "garch_clustering":
            raise ValueError("StationaryGARCHOracle requires spec.variant == 'garch_clustering'")
        super().__init__(spec)
        self.burn_in = int(burn_in)
        self.n_init_particles = int(n_init_particles)
        self._init_rng_seed = int(init_seed)
        # Pre-draw stationary initial conditional variance samples sigma_1^2 ~ pi_stat(. | S=k)
        # Each variable d is an independent 1D GARCH(1,1) process given state k!
        self.stationary_sigma1_samples: list[np.ndarray] = []
        rng = np.random.default_rng(self._init_rng_seed)
        for k in range(self.K):
            sig1 = self._draw_stationary_sigma1_1d(k, n_draws=self.n_init_particles, rng=rng)
            self.stationary_sigma1_samples.append(sig1)

    def _draw_stationary_sigma1_1d(self, state: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
        """Draw stationary initial conditional variance sigma_1^2 after `burn_in` exact GARCH(1,1) steps."""
        omega = self.garch_omegas[state]
        alpha = float(self.spec.garch_alphas[state])
        beta = float(self.spec.garch_betas[state])

        sig2 = np.ones(n_draws, dtype=np.float64)
        for _ in range(self.burn_in):
            z = rng.standard_normal(size=n_draws)
            eps = np.sqrt(sig2) * z
            sig2 = np.clip(omega + alpha * (eps**2) + beta * sig2, 1e-5, 1e4)
        return sig2

    def sample_history(self, state: int, n_trajectories: int, rng: np.random.Generator) -> np.ndarray:
        """Sample history X_{1:H} with initial conditional variance sigma_1^2 drawn from the exact same stationary burn-in."""
        n = int(n_trajectories)
        x = np.zeros((n, self.H, self.D), dtype=np.float64)
        x[:, 0, :] = rng.standard_normal(size=(n, self.D))

        omega = self.garch_omegas[state]
        alpha = float(self.spec.garch_alphas[state])
        beta = float(self.spec.garch_betas[state])

        # Exact stationary burn-in matching self.burn_in
        sig2 = np.ones((n, self.D), dtype=np.float64)
        for _ in range(self.burn_in):
            z = rng.standard_normal(size=(n, self.D))
            eps = np.sqrt(sig2) * z
            sig2 = np.clip(omega + alpha * (eps**2) + beta * sig2, 1e-5, 1e4)

        # Now generate H-1 innovations starting from stationary sigma_1^2 = sig2
        z_hist = rng.standard_normal(size=(n, self.H - 1, self.D))
        eps_hist = np.zeros((n, self.H - 1, self.D), dtype=np.float64)
        for t in range(self.H - 1):
            if t > 0:
                sig2 = np.clip(omega + alpha * (eps_hist[:, t - 1, :] ** 2) + beta * sig2, 1e-5, 1e4)
            eps_hist[:, t, :] = np.sqrt(sig2) * z_hist[:, t, :]

        for t in range(1, self.H):
            x[:, t, :] = self.phi * x[:, t - 1, :] + self.sqrt_om * eps_hist[:, t - 1, :]
        return x.astype(np.float32)

    def conditional_fixed_init_log_likelihood(self, histories: np.ndarray, state: int) -> np.ndarray:
        """V2.1-style approximate conditional log-likelihood assuming fixed sigma_1^2 = 1.0."""
        return super().log_likelihood_history(histories, state)

    def marginal_log_likelihood_stationary(
        self,
        histories: np.ndarray,
        state: int,
        return_terminal_weights: bool = False,
    ) -> np.ndarray | Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stationary-initial-condition integrated marginal log-likelihood log p(X_{1:H} | S=state).

        Because variables d = 1..D evolve as independent 1D GARCH(1,1) processes given S=state,
        we integrate out the latent initial variance sigma_{1,d}^2 ~ pi_stat(. | S=state) per variable:
          log p(e_{1:H-1,d} | S) = log [ (1/P) sum_{p=1}^P prod_{t=1}^{H-1} N(e_{t,d}; 0, sigma_{t,d,p}^2) ]
        and sum across d = 1..D (exact 1D marginalization with zero dimensional collapse).
        """
        x = np.asarray(histories, dtype=np.float64)
        single = x.ndim == 2
        if single:
            x = x[None, :, :]
        N, H, D = x.shape

        log_p1 = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(x[:, 0, :] ** 2, axis=-1))
        e = (x[:, 1:, :] - self.phi * x[:, :-1, :]) / self.sqrt_om  # [N, H-1, D]

        omega = self.garch_omegas[state]
        alpha = float(self.spec.garch_alphas[state])
        beta = float(self.spec.garch_betas[state])

        init_s = self.stationary_sigma1_samples[state]  # [P]
        P = init_s.shape[0]

        # Propagate [N, D, P] deterministically across t = 0 .. H-2
        sig2 = np.broadcast_to(init_s[None, None, :], (N, D, P)).copy()
        log_w = np.zeros((N, D, P), dtype=np.float64)
        log_jac = -np.log(self.sqrt_om)

        for t in range(H - 1):
            if t > 0:
                e_prev_sq = (e[:, t - 1, :] ** 2)[:, :, None]  # [N, D, 1]
                sig2 = np.clip(omega + alpha * e_prev_sq + beta * sig2, 1e-5, 1e4)
            et_sq = (e[:, t, :] ** 2)[:, :, None]
            log_w += -0.5 * (np.log(2.0 * np.pi * sig2) + et_sq / sig2) + log_jac

        # Log-mean-exp over P initial stationary particles per (n, d), then sum over d
        max_lw = np.max(log_w, axis=-1, keepdims=True)
        log_marg_nd = max_lw[..., 0] + np.log(np.mean(np.exp(log_w - max_lw), axis=-1))  # [N, D]
        total = log_p1 + np.sum(log_marg_nd, axis=-1)

        if return_terminal_weights:
            w_norm = np.exp(log_w - max_lw)
            w_norm = w_norm / np.sum(w_norm, axis=-1, keepdims=True)  # [N, D, P]
            # Terminal sigma^2 after observing e_{H-1}: ready for first future step H
            e_last_sq = (e[:, -1, :] ** 2)[:, :, None]
            sig2_next = np.clip(omega + alpha * e_last_sq + beta * sig2, 1e-5, 1e4)
            if single:
                return total[0:1], sig2_next[0], w_norm[0]
            return total, sig2_next, w_norm

        return total[0:1] if single else total

    def particle_filter_log_likelihood(
        self,
        histories: np.ndarray,
        state: int,
        n_particles: int = 256,
        seed: int = 999,
    ) -> np.ndarray:
        """Sequential Monte Carlo (Bootstrap Particle Filter) independent reference for log p(X | S=state).

        Uses an independent stationary prior sample and sequential log-likelihood increments with
        systematic resampling when ESS < 0.5 * P.
        """
        x = np.asarray(histories, dtype=np.float64)
        single = x.ndim == 2
        if single:
            x = x[None, :, :]
        N, H, D = x.shape

        rng = np.random.default_rng(int(seed) + 37 * int(state))
        omega = self.garch_omegas[state]
        alpha = float(self.spec.garch_alphas[state])
        beta = float(self.spec.garch_betas[state])

        log_p1 = -0.5 * (D * np.log(2.0 * np.pi) + np.sum(x[:, 0, :] ** 2, axis=-1))
        e = (x[:, 1:, :] - self.phi * x[:, :-1, :]) / self.sqrt_om  # [N, H-1, D]
        log_jac = -np.log(self.sqrt_om)

        init_s = self._draw_stationary_sigma1_1d(state, n_draws=int(n_particles), rng=rng)  # [P]
        P = int(n_particles)
        sig2 = np.broadcast_to(init_s[None, None, :], (N, D, P)).copy()
        log_w = np.full((N, D, P), -np.log(P), dtype=np.float64)
        log_lik_nd = np.zeros((N, D), dtype=np.float64)

        for t in range(H - 1):
            if t > 0:
                e_prev_sq = (e[:, t - 1, :] ** 2)[:, :, None]
                sig2 = np.clip(omega + alpha * e_prev_sq + beta * sig2, 1e-5, 1e4)
            et_sq = (e[:, t, :] ** 2)[:, :, None]
            inc = -0.5 * (np.log(2.0 * np.pi * sig2) + et_sq / sig2) + log_jac
            log_w_unnorm = log_w + inc
            m = np.max(log_w_unnorm, axis=-1, keepdims=True)
            log_z = m[..., 0] + np.log(np.sum(np.exp(log_w_unnorm - m), axis=-1))
            log_lik_nd += log_z
            log_w = log_w_unnorm - log_z[:, :, None]

            # Systematic resampling if ESS < 0.5 * P
            w = np.exp(log_w)
            ess = 1.0 / np.sum(w * w, axis=-1)
            need_resample = ess < (0.5 * P)
            if np.any(need_resample):
                idxs = np.argwhere(need_resample)
                for n_i, d_i in idxs:
                    cdf = np.cumsum(w[n_i, d_i])
                    cdf[-1] = 1.0
                    u0 = rng.random() / P
                    u = u0 + np.arange(P, dtype=np.float64) / P
                    ancestors = np.searchsorted(cdf, u)
                    sig2[n_i, d_i] = sig2[n_i, d_i, ancestors]
                    log_w[n_i, d_i] = -np.log(P)

        total = log_p1 + np.sum(log_lik_nd, axis=-1)
        return total[0:1] if single else total

    def log_likelihood_history(self, histories: np.ndarray, state: int) -> np.ndarray:
        """Default V2.2 GARCH log-likelihood uses stationary-initial-condition marginalization."""
        return self.marginal_log_likelihood_stationary(histories, state, return_terminal_weights=False)

    def compute_posterior_with_method(self, histories: np.ndarray, method: str = "stationary_marginal") -> np.ndarray:
        """Compute state posterior via 'stationary_marginal', 'particle_filter', or 'fixed_init_approx'."""
        arr = np.asarray(histories, dtype=np.float64)
        single = arr.ndim == 2
        if single:
            arr = arr[None, :, :]
        n = arr.shape[0]
        log_joint = np.zeros((n, self.K), dtype=np.float64)
        for k in range(self.K):
            if method == "stationary_marginal":
                ll = self.marginal_log_likelihood_stationary(arr, k)
            elif method == "particle_filter":
                ll = self.particle_filter_log_likelihood(arr, k)
            elif method == "fixed_init_approx":
                ll = self.conditional_fixed_init_log_likelihood(arr, k)
            else:
                raise ValueError(f"Unknown GARCH posterior method: {method}")
            log_joint[:, k] = ll + self.log_prior[k]
        m_lj = np.max(log_joint, axis=1, keepdims=True)
        log_norm = m_lj + np.log(np.sum(np.exp(log_joint - m_lj), axis=1, keepdims=True))
        pi = np.clip(np.exp(log_joint - log_norm), 0.0, 1.0)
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
        """Sample future trajectories strictly consistent with stationary-marginal filtered terminal sigma_H^2."""
        rng = np.random.default_rng(int(seed))
        hist = np.asarray(history, dtype=np.float64)
        shift = self.condition_shift(condition)

        pi = (
            np.asarray(posterior, dtype=np.float64)
            if posterior is not None
            else self.compute_posterior_with_method(hist, method="stationary_marginal")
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
            _, sig2_next, w_term = self.marginal_log_likelihood_stationary(
                hist, k, return_terminal_weights=True
            )  # sig2_next: [D, P], w_term: [D, P]
            # Draw cnt terminal sigma_{H+1}^2 particles per variable d from exact posterior p(sigma_{H+1}^2 | X, S=k)
            sig2_init = np.zeros((cnt, self.D), dtype=np.float64)
            for d in range(self.D):
                p_idx = rng.choice(sig2_next.shape[1], size=cnt, p=w_term[d])
                sig2_init[:, d] = sig2_next[d, p_idx]

            omega = self.garch_omegas[k]
            alpha = float(self.spec.garch_alphas[k])
            beta = float(self.spec.garch_betas[k])

            z = rng.standard_normal(size=(cnt, self.T, self.D))
            eps = np.zeros((cnt, self.T, self.D), dtype=np.float64)
            sig2_cur = sig2_init
            for t in range(self.T):
                if t > 0:
                    sig2_cur = np.clip(omega + alpha * (eps[:, t - 1, :] ** 2) + beta * sig2_cur, 1e-5, 1e4)
                eps[:, t, :] = np.sqrt(sig2_cur) * z[:, t, :]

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


def audit_garch_posterior_consistency(
    n_per_state: int = 100,
    burn_in: int = 80,
    n_init_particles: int = 128,
    seed: int = 42,
) -> GARCHPosteriorAuditResult:
    """Compare Fixed-Init Conditional Approx vs Stationary-Marginal Integrated vs Particle-Filter GARCH Posteriors."""
    from fdgnet.v2.oracle.oracle_metrics import compute_posterior_diagnostics

    spec = HeavyTailOracleSpec(variant="garch_clustering", dependency_mode="joint")
    oracle = StationaryGARCHOracle(spec=spec, burn_in=burn_in, n_init_particles=n_init_particles, init_seed=seed + 1000)
    rng = np.random.default_rng(int(seed))

    all_h, all_s = [], []
    for k in range(oracle.K):
        all_h.append(oracle.sample_history(k, n_per_state, rng))
        all_s.append(np.full(n_per_state, k, dtype=np.int64))
    histories = np.concatenate(all_h, axis=0)
    states = np.concatenate(all_s, axis=0)

    pi_fixed = oracle.compute_posterior_with_method(histories, method="fixed_init_approx")
    pi_marg = oracle.compute_posterior_with_method(histories, method="stationary_marginal")
    pi_pf = oracle.compute_posterior_with_method(histories, method="particle_filter")

    d_fixed = compute_posterior_diagnostics(pi_fixed, states, num_states=oracle.K)
    d_marg = compute_posterior_diagnostics(pi_marg, states, num_states=oracle.K)
    d_pf = compute_posterior_diagnostics(pi_pf, states, num_states=oracle.K)

    var_means = {f"state_{k}": float(np.mean(oracle.stationary_sigma1_samples[k])) for k in range(oracle.K)}
    var_stds = {f"state_{k}": float(np.std(oracle.stationary_sigma1_samples[k])) for k in range(oracle.K)}

    return GARCHPosteriorAuditResult(
        n_samples=int(histories.shape[0]),
        fixed_init_accuracy=float(d_fixed["accuracy"]),
        stationary_marginal_accuracy=float(d_marg["accuracy"]),
        particle_filter_accuracy=float(d_pf["accuracy"]),
        fixed_init_nll=float(d_fixed["nll"]),
        stationary_marginal_nll=float(d_marg["nll"]),
        particle_filter_nll=float(d_pf["nll"]),
        fixed_init_brier=float(d_fixed["brier_score"]),
        stationary_marginal_brier=float(d_marg["brier_score"]),
        particle_filter_brier=float(d_pf["brier_score"]),
        max_abs_diff_marginal_vs_pf=float(np.max(np.abs(pi_marg - pi_pf))),
        mean_abs_diff_marginal_vs_pf=float(np.mean(np.abs(pi_marg - pi_pf))),
        mean_abs_diff_fixed_vs_marginal=float(np.mean(np.abs(pi_fixed - pi_marg))),
        stationary_init_var_means=var_means,
        stationary_init_var_stds=var_stds,
    )
