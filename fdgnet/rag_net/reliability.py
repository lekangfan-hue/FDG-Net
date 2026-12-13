"""Labels and reliability have no arguments for Oracle directions or evaluation strata."""
from dataclasses import dataclass

import numpy as np
from .nested_variance import nested


@dataclass(frozen=True)
class Scale:
    gap: float
    variance: float
    eps: float

    def __post_init__(self):
        x = np.array([self.gap, self.variance, self.eps])
        if not np.isfinite(x).all() or x.min() <= 0:
            raise ValueError("Positive finite training scales required")


def fit_scale(train_means, train_variances, factor=1e-10):
    a = float(np.median(np.square(train_means)))
    b = float(np.median(train_variances))
    return Scale(a, b, (a + b)*factor)


def split_histories(g, ids=None):
    if len(g) < 4 or len(g) % 2:
        raise ValueError("Expected two equal halves of at least two histories")
    if ids is not None and (len(ids) != len(g) or len(set(ids)) != len(g)):
        raise ValueError("Repeated or missing history replicate ID")
    return np.split(g, 2, axis=0)


def cross_fitted_reliability(m1, v1, m2, v2, eps):
    y1, y2 = np.sign(m1), np.sign(m2)
    a12 = np.maximum(y1*m2, 0.)**2
    a21 = np.maximum(y2*m1, 0.)**2
    return y1, y2, a12 / (a12 + v2 + eps), a21 / (a21 + v1 + eps)


def shuffle_pairs(weight, anchors, rng, valid):
    shuffled = weight.copy()
    for anchor in np.unique(anchors):
        idx = np.flatnonzero((anchors == anchor) & valid)
        shuffled[:, idx] = weight[:, rng.permutation(idx)]
    return shuffled


def score_bank(gaps, anchors, scale, seed, ids=None):
    """Return (full, first, second) moments and fixed (directions, weights) arrays."""
    full = nested(gaps)
    a, b = map(nested, split_histories(gaps, ids))
    if np.shape(anchors) != full.mean.shape:
        raise ValueError("One anchor required per triplet")
    y = np.sign(full.mean)[None]
    squared = full.mean[None]**2
    v = full.mean_variance[None]
    out = {"uniform": (y, np.ones_like(y)),
           "gap_only": (y, squared/(squared+scale.gap)),
           "variance_only": (y, scale.variance/(scale.variance+v)),
           "cantelli_plugin": (y, squared/(squared+v+scale.eps))}
    def cross(v1, v2):
        y1,y2,w12,w21 = cross_fitted_reliability(a.mean, v1, b.mean, v2, scale.eps)
        return np.stack((y1, y2)), np.stack((w12, w21))
    ys, ws = cross(a.mean_variance, b.mean_variance)
    agreement = np.broadcast_to(ys[0] * ys[1] > 0, ys.shape).astype(float)
    others = np.stack([b.mean, a.mean])**2
    out.update(uniform_split=(ys, np.ones_like(ws)),
               history_only=cross(np.maximum(a.history,0)/a.b, np.maximum(b.history,0)/b.b),
               future_only=cross(a.future/(a.b*a.c), b.future/(b.b*b.c)),
               cantelli_cross_fitted=(ys,ws),
               agreement=(ys,agreement),
               gap_agreement=(ys,agreement * others/(others+scale.gap)),
               shuffled_reliability=(ys,shuffle_pairs(ws, anchors, np.random.default_rng(seed), (ys != 0).all(0))))
    for key, (labels, weights) in out.items():
        if not np.isfinite(weights).all() or weights.min() < 0 or weights.max() > 1:
            raise ArithmeticError(key)
        out[key] = labels, np.where(labels != 0, weights, 0.)
    return (full, a, b), out
