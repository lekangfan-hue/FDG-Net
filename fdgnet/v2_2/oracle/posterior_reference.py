"""Phase 2: Oracle Posterior Reference (statistical information upper bound) & posterior calibration diagnostics."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def compute_posterior_calibration_metrics(
    posteriors: np.ndarray,
    true_states: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute Posterior NLL, Brier Score, Accuracy, Entropy, Normalized Entropy, and ECE."""
    pi = np.clip(np.asarray(posteriors, dtype=np.float64), 1e-12, 1.0)
    pi = pi / np.sum(pi, axis=1, keepdims=True)
    y = np.asarray(true_states, dtype=np.int64)
    n, k = pi.shape

    preds = np.argmax(pi, axis=1)
    acc = float(np.mean(preds == y))
    p_true = pi[np.arange(n), y]
    nll = float(-np.mean(np.log(p_true)))

    one_hot = np.zeros_like(pi)
    one_hot[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((pi - one_hot) ** 2, axis=1)))

    entropy = float(np.mean(-np.sum(pi * np.log(pi), axis=1)))
    norm_entropy = float(entropy / np.log(max(k, 2)))

    # Expected Calibration Error (ECE) on top-1 confidence
    conf = np.max(pi, axis=1)
    correct = (preds == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for b in range(int(n_bins)):
        lo, hi = edges[b], edges[b + 1]
        if b == int(n_bins) - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))

    return {
        "posterior_accuracy": acc,
        "posterior_nll": nll,
        "posterior_brier": brier,
        "posterior_entropy": entropy,
        "posterior_norm_entropy": norm_entropy,
        "posterior_ece": float(ece),
    }


def oracle_posterior_reference_embedding(
    posteriors: np.ndarray,
    state_coords: np.ndarray | None = None,
    conditions: np.ndarray | None = None,
    include_condition: bool = False,
) -> np.ndarray:
    """Build Oracle Posterior Reference embedding (statistical information upper bound ONLY).

    Maps each anchor's exact Bayesian posterior pi(X_i) in Delta^{K-1} to the posterior-expected
    state-geometry coordinate sum_k pi_k(X_i) * psi_k, where psi_k are Classical MDS coordinates of
    the true inter-state Wasserstein geometry (avoiding equilateral-simplex distance ties).
    Strictly used for evaluation upper-bound comparison — NEVER passed to any learned model.
    """
    pi = np.asarray(posteriors, dtype=np.float64)
    if state_coords is not None:
        coords = np.asarray(state_coords, dtype=np.float64)  # [K, r]
        emb = (pi @ coords).astype(np.float32)
    else:
        emb = pi.astype(np.float32)
    if include_condition and conditions is not None:
        c = np.asarray(conditions, dtype=np.float32)[:, 0:1]
        return np.concatenate([emb, 0.5 * np.tanh(c)], axis=1)
    return emb


def classical_mds_from_distance_matrix(dist_mat: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Compute exact Classical MDS coordinates psi in R^{K x r} preserving pairwise distances."""
    D = np.asarray(dist_mat, dtype=np.float64)
    K = D.shape[0]
    D2 = D * D
    J = np.eye(K) - np.ones((K, K)) / float(K)
    B = -0.5 * (J @ D2 @ J)
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order][:n_components], 0.0)
    eigvecs = eigvecs[:, order][:, :n_components]
    return (eigvecs * np.sqrt(eigvals)[None, :]).astype(np.float64)
