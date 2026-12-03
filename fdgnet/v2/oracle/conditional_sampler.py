"""V2 Conditional Future Sampler enforcing 3 independent MC streams (MC-A, MC-B, MC-C) and CRN for Condition-only."""

from __future__ import annotations

from typing import Optional

import numpy as np

from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle
from fdgnet.v2.oracle.state_posterior import compute_state_posterior


def sample_future_conditional(
    oracle: HistoryStateOracle,
    history: np.ndarray,
    condition: np.ndarray,
    n_mc: int,
    seed: int,
    posterior: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Draw [n_mc, T, D] future trajectories from exact P(Y | X, C) = sum_k P(S=k|X) P(Y|X,C,S=k).

    Never accepts or reads true_state. Uses observable history and condition only.
    """
    rng = np.random.default_rng(int(seed))
    hist = np.asarray(history, dtype=np.float64)
    cond = np.asarray(condition, dtype=np.float64)
    mode = oracle.spec.dependency_mode
    shift = oracle.condition_shift(cond)  # [D]

    if mode == "condition_only":
        # Strictly Y _|_ (X, S) | C
        z = oracle.simulate_independent_future(n_mc=int(n_mc), rng=rng)
        return (z + shift[None, None, :]).astype(np.float32)

    pi = (
        np.asarray(posterior, dtype=np.float64)
        if posterior is not None
        else compute_state_posterior(oracle, hist)
    )
    pi = pi / np.sum(pi)
    sampled_states = rng.choice(oracle.K, size=int(n_mc), p=pi)

    out = np.zeros((int(n_mc), oracle.T, oracle.D), dtype=np.float64)
    last_x = hist[-1]
    for k in range(oracle.K):
        mask = sampled_states == k
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        out[mask] = oracle.simulate_state_future(last_x, state=k, n_mc=cnt, rng=rng)

    if mode == "joint":
        out = out + shift[None, None, :]
    return out.astype(np.float32)


def sample_batch_conditional_futures(
    oracle: HistoryStateOracle,
    histories: np.ndarray,
    conditions: np.ndarray,
    n_mc: int,
    stream_seed: int,
    posteriors: Optional[np.ndarray] = None,
    use_crn_for_condition_only: bool = True,
) -> np.ndarray:
    """Draw [N, n_mc, T, D] conditional futures for a batch of N anchors from a dedicated MC stream.

    For `condition_only` mode with `use_crn_for_condition_only=True`, all anchors share Common
    Random Numbers (CRN) for the state-independent base process Z^{ind} shifted by mu(C_i),
    eliminating spurious positive empirical W1 noise within identical Condition Groups.
    """
    n = histories.shape[0]
    mode = oracle.spec.dependency_mode

    if mode == "condition_only" and use_crn_for_condition_only:
        rng = np.random.default_rng(int(stream_seed))
        base_z = oracle.simulate_independent_future(n_mc=int(n_mc), rng=rng)  # [n_mc, T, D]
        shifts = oracle.condition_shift(conditions)  # [N, D]
        out = base_z[None, :, :, :] + shifts[:, None, None, :]
        return out.astype(np.float32)

    if posteriors is None and mode != "condition_only":
        posteriors = compute_state_posterior(oracle, histories)

    out = np.zeros((n, int(n_mc), oracle.T, oracle.D), dtype=np.float32)
    for i in range(n):
        pi_i = posteriors[i] if posteriors is not None else None
        out[i] = sample_future_conditional(
            oracle=oracle,
            history=histories[i],
            condition=conditions[i],
            n_mc=int(n_mc),
            seed=int(stream_seed) + i * 7919,
            posterior=pi_i,
        )
    return out
