"""Exact numerically stable Bayesian posterior P(S=s_k | X) using observable history only."""

from __future__ import annotations

import numpy as np

from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle


def compute_state_posterior(
    oracle: HistoryStateOracle,
    histories: np.ndarray,
) -> np.ndarray:
    """Compute exact Bayesian posterior pi_{ik} = P(S=s_k | X_i) strictly from histories X.

    Uses log-sum-exp stabilization. Never accesses true states, futures, or conditions.
    Args:
        oracle: Configured HistoryStateOracle instance.
        histories: [N, H, D] or [H, D] observable history trajectories.
    Returns:
        posterior: [N, K] (or [K] if input is 2D) probability array summing to 1.
    """
    arr = np.asarray(histories, dtype=np.float64)
    single = arr.ndim == 2
    if single:
        arr = arr[None, :, :]

    n = arr.shape[0]
    k_states = oracle.K
    log_joint = np.zeros((n, k_states), dtype=np.float64)
    for k in range(k_states):
        log_lik = oracle.log_likelihood_history(arr, state=k)
        log_joint[:, k] = log_lik + oracle.log_prior[k]

    # Log-sum-exp stabilization
    max_lj = np.max(log_joint, axis=1, keepdims=True)
    log_norm = max_lj + np.log(np.sum(np.exp(log_joint - max_lj), axis=1, keepdims=True))
    posterior = np.exp(log_joint - log_norm)
    # Guard exact simplex normalization
    posterior = np.clip(posterior, 0.0, 1.0)
    posterior = posterior / np.sum(posterior, axis=1, keepdims=True)

    if single:
        return posterior[0].astype(np.float64)
    return posterior.astype(np.float64)
