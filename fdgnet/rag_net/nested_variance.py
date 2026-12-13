from typing import NamedTuple

import numpy as np
from experiments.v2_3_2_theory_validation.variance_decomposition import variance_components


class Moments(NamedTuple):
    mean: np.ndarray
    history: np.ndarray
    future: np.ndarray
    single: np.ndarray
    mean_variance: np.ndarray
    b: int
    c: int


def nested(gaps):
    g = np.asarray(gaps, dtype=np.float64)
    if g.ndim != 3 or not g.shape[-1] or not np.isfinite(g).all():
        raise ValueError("Expected finite [B, C, Q] gaps")
    b, c, _ = g.shape
    h, f, single, _, _ = variance_components(g)
    by_history = g.mean(1)
    mean_variance = by_history.var(0, ddof=1) / b
    if not np.allclose(mean_variance, h/b + f/(b*c), rtol=1e-10, atol=1e-15):
        raise ArithmeticError("Mean variance identity failed")
    return Moments(by_history.mean(0), h, f, single, mean_variance, b, c)
