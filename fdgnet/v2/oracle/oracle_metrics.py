"""Oracle Posterior diagnostic metrics: Accuracy, NLL, Brier Score, Entropy, Confusion Matrix."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


def compute_posterior_diagnostics(
    posteriors: np.ndarray,
    true_states: np.ndarray,
    num_states: int = 3,
) -> Dict[str, Any]:
    """Evaluate Bayesian posterior quality strictly post-hoc (never fed to DGCE)."""
    pi = np.asarray(posteriors, dtype=np.float64)
    y = np.asarray(true_states, dtype=np.int64)
    n = y.shape[0]
    eps = 1e-12
    pi_clip = np.clip(pi, eps, 1.0)

    pred = np.argmax(pi, axis=1)
    accuracy = float(np.mean(pred == y))

    # Negative Log-Likelihood
    nll = float(-np.mean(np.log(pi_clip[np.arange(n), y])))

    # Multi-class Brier score: mean over samples of sum_k (pi_{ik} - 1[y_i = k])^2
    one_hot = np.zeros((n, num_states), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    brier = float(np.mean(np.sum((pi - one_hot) ** 2, axis=1)))

    # Mean Shannon entropy of posterior
    entropy = float(np.mean(-np.sum(pi_clip * np.log(pi_clip), axis=1)))
    max_entropy = float(np.log(num_states))

    # Confusion matrix [true, pred]
    cm = np.zeros((num_states, num_states), dtype=np.int64)
    for t_s, p_s in zip(y, pred):
        cm[int(t_s), int(p_s)] += 1

    # Per-state accuracy
    per_state_acc = {}
    for k in range(num_states):
        mask = y == k
        per_state_acc[f"state_{k}"] = float(np.mean(pred[mask] == k)) if np.any(mask) else float("nan")

    return {
        "accuracy": accuracy,
        "nll": nll,
        "brier_score": brier,
        "entropy": entropy,
        "normalized_entropy": entropy / max(max_entropy, 1e-12),
        "confusion_matrix": cm.tolist(),
        "per_state_accuracy": per_state_acc,
        "n_samples": int(n),
    }
