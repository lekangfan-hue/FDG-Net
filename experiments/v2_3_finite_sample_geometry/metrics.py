"""Seed-panel statistics for distances, rankings and calibration."""

import numpy as np
from scipy.stats import rankdata

from fdgnet.mc_pos.calibration import probability_metrics
from fdgnet.mc_pos.soft_ordinal import half_vote
from .estimation import margins, votes_and_scores


BUCKETS = ("Near-tie", "Small-gap", "Medium-gap", "Large-gap")


def _corr(a, b):
    x = rankdata(a, axis=-1)
    y = rankdata(b, axis=-1)
    x -= x.mean(axis=-1, keepdims=True)
    y -= y.mean(axis=-1, keepdims=True)
    denom = np.sqrt((x*x).sum(axis=-1) * (y*y).sum(axis=-1))
    return np.divide((x*y).sum(axis=-1), denom, out=np.zeros_like(denom), where=denom>0)


def _tau(a, b):
    i, j = np.triu_indices(len(b), 1)
    a_sign = np.sign(a[:, i]-a[:, j])
    b_sign = np.sign(b[i]-b[j])
    denominator = np.sqrt(np.count_nonzero(a_sign, axis=1).astype(float)*np.count_nonzero(b_sign))
    agreement = (a_sign*b_sign).sum(axis=1)
    return float(np.divide(agreement, denominator, out=np.zeros_like(denominator), where=denominator>0).mean())


def _acc(prob, truth):
    sign = half_vote(prob-.5)
    return float((sign*truth + (1-sign)*(1-truth)).mean())


def _topk(value, ref, pair_i, pair_j, n, k):
    size = len(value)
    m = np.full((size, n, n), np.inf)
    ref_matrix = np.full((n, n), np.inf)
    m[:, pair_i, pair_j] = m[:, pair_j, pair_i] = value
    ref_matrix[pair_i, pair_j] = ref_matrix[pair_j, pair_i] = ref
    indices = np.argsort(m, axis=-1)[..., :k]
    oracle = np.argsort(ref_matrix, axis=-1)[..., :k]
    return float((indices[..., None] == oracle[None, :, None, :]).any(axis=-1).mean())


def classify_reference(reference, streams, left, right, multiple):
    truth_gap = margins(reference, left, right)
    a, b = margins(streams, left, right)
    robust = (a*b > 0) & (np.abs(truth_gap) > multiple*np.abs(a-b))
    ordered = np.argsort(np.abs(truth_gap), kind="stable")
    labels = np.zeros(len(truth_gap), dtype=int)
    for i, segment in enumerate(np.array_split(ordered, 4)):
        labels[segment] = i
    return truth_gap, robust, labels


def summarize_cell(raw, index, identity, cfg, slope):
    m, r = map(int, raw["allocation"][index])
    d = raw["distance"][index].astype(np.float64)
    ref = raw["reference_distance"].astype(np.float64)
    left, right = raw["triplet_left"], raw["triplet_right"]
    truth_gap, robust, buckets = classify_reference(ref, raw["reference_streams"], left, right,
                                                     cfg["reference"]["stable_gap_multiple"])
    truth = half_vote(truth_gap)
    cloud_gaps = margins(d, left, right)
    predicted = votes_and_scores(cloud_gaps, margins(raw["hard_pooled"][index], left, right), cfg, slope)
    holdout = half_vote(cloud_gaps[:, cfg["vote_clouds"]])
    leading = {**identity, "M": m, "R": r, "B": len(d), "reference_robust_share": float(robust.mean())}
    expectation = d.mean(axis=(0, 1))
    bias = expectation - ref
    var = d.var(axis=(0, 1))
    within = d.var(axis=1).mean(axis=0)
    between = d.mean(axis=1).var(axis=0)
    adjusted_within = d.shape[1] / (d.shape[1] - 1) * within
    adjusted_between = len(d) / (len(d) - 1) * between - adjusted_within / d.shape[1]
    mse = ((d-ref)**2).mean(axis=(0, 1))
    absolute = np.abs(bias)
    measured = ref > 1e-6
    estimated_votes = half_vote(cloud_gaps)
    score = float((estimated_votes*truth + (1-estimated_votes)*(1-truth)).mean())
    distance_rows = [{
        **leading, "distance_bias": float(bias.mean()), "distance_abs_bias": float(absolute.mean()),
        "distance_rel_bias": float((bias[measured]/ref[measured]).mean()) if measured.any() else np.nan,
        "distance_variance": float(var.mean()), "within_history_future_variance": float(within.mean()),
        "between_history_mean_variance": float(between.mean()), "distance_mse": float(mse.mean()),
        "adjusted_within_history_variance": float(adjusted_within.mean()),
        "adjusted_between_history_variance": float(adjusted_between.mean()),
        "distance_bias_squared": float(np.square(bias).mean()),
        "distance_rmse": float(np.sqrt(mse.mean())),
        "spearman": float(_corr(d.reshape(-1,len(ref)), ref).mean()),
        "kendall": _tau(d.reshape(-1,len(ref)), ref), "pairwise_accuracy": score, "pairwise_error": 1-score,
        "top_k_precision": _topk(d.reshape(-1,len(ref)), ref, raw["pair_i"], raw["pair_j"], len(raw["histories"]), cfg["ranking"]["top_k"]),
        "mc_pos_probability_variance": float(predicted["MC-POS"].var(axis=0).mean()),
        **probability_metrics(predicted["MC-POS"].ravel(), holdout.reshape(1,-1), cfg["ranking"]["probability_bins"]),
    }]
    distance_rows[0]["top_k_recall"] = distance_rows[0]["top_k_precision"]
    predicted["Oracle Ranking"] = np.broadcast_to(truth, holdout.shape)
    predicted["Single-cloud ranking"] = half_vote(cloud_gaps[:, 0])
    gap_rows, calibration = [], []
    gap_stats = {}
    for i in range(len(BUCKETS)):
        selected = buckets == i
        selected_pairs = np.r_[left[selected], right[selected]]
        gap_stats[i] = dict(
            distance_bias=float(bias[selected_pairs].mean()),
            distance_variance=float(var[selected_pairs].mean()),
            distance_mse=float(mse[selected_pairs].mean()),
            single_distance_gap_variance=float(cloud_gaps[..., selected].var(axis=(0, 1)).mean()),
        )
    for method, p in predicted.items():
        for i, name in enumerate(BUCKETS):
            mask = buckets == i
            usable = mask & robust
            estimates, outcomes = p[:, mask], holdout[:, mask]
            clipped = estimates.ravel()
            realized = outcomes.ravel()
            bins = np.minimum((clipped*cfg["ranking"]["probability_bins"]).astype(int), cfg["ranking"]["probability_bins"]-1)
            cal = probability_metrics(clipped, realized[None,:], cfg["ranking"]["probability_bins"])
            accuracy = _acc(estimates, truth[mask])
            gap_rows.append({
                **leading, "method": method, "gap": name, "triplets": int(mask.sum()), "stable_triplets": int(usable.sum()),
                "gap_min": float(np.abs(truth_gap[mask]).min()), "gap_max": float(np.abs(truth_gap[mask]).max()),
                "gap_mean": float(np.abs(truth_gap[mask]).mean()), "pairwise_accuracy": accuracy, "pairwise_error": 1-accuracy,
                "stable_pairwise_accuracy": _acc(p[:, usable], truth[usable]) if usable.any() else np.nan,
                "kendall": _tau(estimates, truth_gap[mask]),
                "spearman": float(_corr(estimates, truth_gap[mask]).mean()),
                "probability_variance": float(estimates.var(axis=0).mean()),
                **gap_stats[i],
                "oracle_brier": float(((estimates-truth[mask])**2).mean()),
                **cal,
            })
            for bucket in np.unique(bins):
                active = bins == bucket
                calibration.append({
                    **leading, "method": method, "gap": name, "bin": int(bucket), "n": int(active.sum()),
                    "probability": float(clipped[active].mean()), "heldout_frequency": float(realized[active].mean()),
                })
    return distance_rows, gap_rows, calibration
