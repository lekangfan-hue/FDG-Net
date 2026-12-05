"""Calibration against independent repeat signs and, separately, oracle ordering."""

import numpy as np


def probability_metrics(estimate, reference, bins=10):
    """Brier risk for a new repeat sign, with ties represented as half a vote.

    Reference has shape [reference repeats, triplets]. Retaining its second
    moment gives squared error for the ternary score, including ties.
    """
    estimate = np.asarray(estimate)
    reference = np.asarray(reference)
    mean = reference.mean(axis=0)
    if estimate.shape != mean.shape or not estimate.size:
        raise ValueError("Predictions and reference triplets must align")
    bucket = np.minimum((estimate * bins).astype(int), bins - 1)
    ece = sum(abs((estimate[bucket == k] - mean[bucket == k]).sum())
              for k in range(bins)) / len(estimate)
    return {
        "probability_mae": float(np.abs(estimate - mean).mean()),
        "brier_score": float(((estimate[None, :] - reference) ** 2).mean()),
        "ece": float(ece),
    }
