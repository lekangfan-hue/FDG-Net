"""Ordinal and neighborhood evaluation on separately constructed references."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr

from .distances import energy_values, pair_indices, symmetric_matrix
from .mc_sampling import draw
from .soft_ordinal import half_vote, triplet_margins, within_triplets


def safe_rho(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return 0.0
    return float(spearmanr(x, y).statistic)


def test_reference(oracle, anchors, scales, cfg, device, stream):
    groups = anchors["group_id"]
    pairs = pair_indices(groups)
    size = cfg["reference"]["draws"]
    streams = [energy_values(draw(oracle, anchors, size, *stream, "geometry", r),
                             scales, pairs, device) for r in range(2)]
    target = (streams[0] + streams[1]) / 2
    rho = safe_rho(*streams)
    rel = float(np.abs(streams[0] - streams[1]).mean() / max(target.mean(), 1e-8))
    gate = rho >= cfg["reference"]["min_rho"] and rel <= cfg["reference"]["max_relative_error"]
    return symmetric_matrix(target, pairs, len(groups)), np.stack(streams), {
        "reference_rho": rho, "reference_relative_error": rel, "reference_passed": bool(gate),
        "reference_draws_per_stream": size,
    }


def within_spearman(z, reference, groups):
    i, j = pair_indices(groups)
    return safe_rho(np.linalg.norm(z[i] - z[j], axis=1), reference[i, j])


def within_geometry(z, reference, groups, k=3):
    d = cdist(z, z)
    i, j = pair_indices(groups)
    triplets = within_triplets(groups)
    true_gap = triplet_margins(reference, triplets)
    pred = half_vote(triplet_margins(d, triplets))
    target = half_vote(true_gap)
    decisive = true_gap != 0
    agreement = (pred * target + (1 - pred) * (1 - target))[decisive].mean()
    mask = (groups[:, None] == groups[None, :]) & ~np.eye(len(groups), dtype=bool)
    nn = np.argsort(np.where(mask, d, np.inf), axis=1)[:, :k]
    ref = np.argsort(np.where(mask, reference, np.inf), axis=1)[:, :k]
    overlap = (nn[..., None] == ref[:, None, :]).any(axis=-1).sum(axis=1)
    return {
        "within_spearman": safe_rho(d[i, j], reference[i, j]),
        "within_kendall": float(kendalltau(d[i, j], reference[i, j]).statistic) if np.ptp(d[i, j]) else 0.0,
        "pairwise_accuracy": float(agreement),
        "local_energy": float(np.take_along_axis(reference, nn, axis=1).mean()),
        "precision_at_3": float((overlap / k).mean()),
        "neighborhood_overlap_at_3": float((overlap / (2 * k - overlap)).mean()),
    }
