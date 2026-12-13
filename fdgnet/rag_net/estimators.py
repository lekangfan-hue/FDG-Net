"""Use the audited Energy estimators. All returned statistics are squared."""
import numpy as np
from experiments.v2_3_2_theory_validation.energy_estimators import (
    diameter_components, energy_squared_v_pairs,
)
from experiments.v2_3_finite_sample_geometry.estimation import margins, pair_to_triplets
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories


def from_terms(raw, within, diagonal, pairs, r):
    v, u, _ = diameter_components(raw, within, diagonal, *pairs, r)
    if not np.isfinite(v).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite Energy estimate")
    return v, u


def estimate(clouds, scales, device):
    z = transform_trajectories(clouds, scales, TRAJECTORY)
    b, c, n, r, d = z.shape
    pairs = np.triu_indices(n, 1)
    offset = n * np.arange(b*c)[:, None]
    i, j = [(offset + p).ravel() for p in pairs]
    raw, off, diag = energy_squared_v_pairs(z.reshape(b*c*n, r, d), i, j, device)
    return from_terms(raw.reshape(b,c,-1), off.reshape(b,c,n), diag.reshape(b,c,n), pairs, r)


def gap_arrays(v, u, n):
    triples, left, right = pair_to_triplets(np.triu_indices(n, 1), n)
    return triples, margins(v, left, right), margins(u, left, right)
