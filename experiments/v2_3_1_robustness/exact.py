"""Exact two-sided paired sign-flip test for independent seed means."""
import numpy as np


def signed_sums(values):
    sums = np.array([0.])
    for value in values:
        sums = np.concatenate((sums - value, sums + value))
    return sums


def exact_sign_flip(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan
    cut = len(x) // 2
    left, right = signed_sums(x[:cut]), np.sort(signed_sums(x[cut:]))
    threshold = abs(x.sum())
    slack = np.finfo(float).eps * max(np.abs(x).sum(), np.finfo(float).tiny) * 32
    if threshold <= slack:
        return 1.
    limit = threshold - slack
    count = np.searchsorted(right, -limit - left, side="right").sum()
    count += (len(right) - np.searchsorted(right, limit - left, side="left")).sum()
    return float(count / (len(left) * len(right)))
