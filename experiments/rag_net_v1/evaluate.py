"""Held-out, single-condition smoke evaluation. Call only after training."""

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import kendalltau, spearmanr

from experiments.v2_3_finite_sample_geometry.estimation import margins, pair_to_triplets
from experiments.v2_3_finite_sample_geometry.metrics import BUCKETS, classify_reference
from experiments.v2_3_finite_sample_geometry.oracle import reference
from experiments.v2_3_2_theory_validation.reference_loader import half_error
from .common import OLD, SMOKE


def make_targets(banks, device):
    """Return pickle-free arrays and an ordered list of JSON diagnostics."""
    n = SMOKE["contexts_per_panel"]
    pairs = np.triu_indices(n, 1)
    triplets, left, right = pair_to_triplets(pairs, n)
    settings = {**OLD["reference"], "draws_per_stream": SMOKE["reference_draws_per_stream"]}
    cfg = {**OLD, "reference": settings}
    details, rows = [], []
    for bank in banks:
        family, dimension, seed = bank.key[:3]
        if (len(bank.histories) != n or len(bank.conditions) != n
                or not np.all(bank.conditions == bank.conditions[:1])
                or not np.array_equal(bank.pairs, pairs)):
            raise ValueError("Expected one common condition and canonical upper-triangle pairs")
        distance, streams, half_diff, attempts, checks = reference(bank, cfg, device)
        if not np.isfinite(attempts).all():
            raise ValueError(f"Non-finite reference for {bank.key}")
        # The established strata and uncertainty test use root distances.
        _, stable, bins = classify_reference(
            distance, streams, left, right, settings["stable_gap_multiple"])
        gap = margins(distance**2, left, right)
        identity = dict(mechanism=str(family), dimension=int(dimension), data_seed=int(seed))
        passed = bool(checks[-1]["passed"])
        rows.append(dict(**identity, reference_passed=passed, reference_distance=distance,
                         reference_streams=streams, reference_half_difference=half_diff,
                         reference_squared_streams=attempts[-1], oracle_gap=gap,
                         stable=stable, bins=bins))
        # The tiny-gap count is diagnostic only. It never changes labels or strata.
        details.append(dict(**identity, passed=passed, attempts=checks,
                            oracle_ties=int((gap == 0).sum()),
                            nonzero_gap_at_most_1e_12=int(((gap != 0) & (abs(gap) <= 1e-12)).sum()),
                            min_abs_gap=float(abs(gap).min()), max_abs_gap=float(abs(gap).max()),
                            stable_triplets=int(stable.sum()),
                            stable_near_tie_count=int((stable & (bins == 0)).sum())))
    if not rows:
        raise ValueError("No test panels")
    targets = {name: np.stack([r[name] for r in rows]) for name in rows[0]}
    targets.update(pair_i=pairs[0], pair_j=pairs[1], triplets=triplets,
                   triplet_left=left, triplet_right=right)
    return targets, details


def metrics(z, targets):
    """Score all panels, including failed reference checks and exact ties.

    The two rank correlations use the 28 distinct pairs within a panel.
    A tie on either side counts as half an error on that triplet.
    Undefined correlations and empty subgroups are explicit JSON nulls.
    """
    z = np.asarray(z, dtype=np.float64)
    shape = (len(targets["reference_distance"]), SMOKE["contexts_per_panel"])
    if z.ndim != 3 or z.shape[:2] != shape or z.shape[2] == 0 or not np.isfinite(z).all():
        raise ValueError(f"Expected finite [panels, contexts, embedding_dim] with prefix {shape}")
    rows = []
    for p, embedding in enumerate(z):
        predicted = pdist(embedding, metric="euclidean")
        gap = margins(predicted, targets["triplet_left"], targets["triplet_right"])
        oracle = targets["oracle_gap"][p]
        ref = targets["reference_distance"][p]
        stable, bins = targets["stable"][p], targets["bins"][p]
        error = half_error(gap, oracle)
        ranked = np.ptp(predicted) > 0 and np.ptp(ref) > 0
        row = dict(mechanism=str(targets["mechanism"][p]), data_seed=int(targets["data_seed"][p]),
                   dimension=int(targets["dimension"][p]), reference_passed=bool(targets["reference_passed"][p]),
                   triplets=len(gap), oracle_ties=int((oracle == 0).sum()),
                   prediction_ties=int((gap == 0).sum()), stable_triplets=int(stable.sum()),
                   within_condition_pairwise_accuracy=float(1 - error.mean()),
                   within_condition_spearman=float(spearmanr(predicted, ref).statistic) if ranked else None,
                   kendall_tau=float(kendalltau(predicted, ref, variant="b").statistic) if ranked else None,
                   stable_pairwise_accuracy=float(1 - error[stable].mean()) if stable.any() else None,
                   non_tie_pairwise_accuracy=float(1 - error[oracle != 0].mean()) if (oracle != 0).any() else None)
        for i, label in enumerate(BUCKETS):
            name = label.lower().replace("-", "_")
            for prefix, group in (("", bins == i), ("stable_", stable & (bins == i))):
                row[prefix + name + "_count"] = int(group.sum())
                row[prefix + name + "_error"] = float(error[group].mean()) if group.any() else None
        rows.append(row)
    return rows
