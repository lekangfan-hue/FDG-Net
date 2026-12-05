"""Scoped adapters for the frozen trajectory Energy Distance."""

import numpy as np

from fdgnet.ucogl.distances import TrajectoryMapConfig, compute_pairwise_distances


TRAJECTORY = TrajectoryMapConfig(alphas=(1.0, 0.5, 0.25))


def pair_indices(groups, within=True):
    i, j = np.triu_indices(len(groups), 1)
    if within:
        keep = groups[i] == groups[j]
        return i[keep], j[keep]
    return i, j


def energy_values(clouds, scales, pairs, device):
    return compute_pairwise_distances(clouds, scales, *pairs, metric="trajectory_energy",
                                      traj_cfg=TRAJECTORY, device=device)


def symmetric_matrix(values, pairs, n):
    matrix = np.zeros((*values.shape[:-1], n, n), dtype=np.float32)
    i, j = pairs
    matrix[..., i, j] = matrix[..., j, i] = values
    return matrix
