"""Independent finite-history and finite-future sampling on a fixed Oracle panel."""

import numpy as np
from scipy.special import expit

from fdgnet.mc_pos.soft_ordinal import half_vote, within_triplets
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import trajectory_energy_distance_pairs, transform_trajectories
from .oracle import role_seed


def historical_likelihoods(bank, maximum, repetitions):
    oracle = bank.oracle
    logs = np.empty((len(bank.histories), repetitions, maximum, oracle.K))
    for i, target_weights in enumerate(bank.true_weights):
        rng = np.random.default_rng(role_seed(bank.key, "finite_history", i))
        labels = rng.choice(oracle.K, size=repetitions * maximum, p=target_weights)
        histories = np.empty((len(labels), oracle.H, oracle.D), dtype=np.float32)
        for k in range(oracle.K):
            selected = np.flatnonzero(labels == k)
            if len(selected):
                histories[selected] = oracle.sample_history(k, len(selected), rng)
        for k in range(oracle.K):
            for start in range(0, len(labels), 256):
                target = slice(start, start + 256)
                lo = np.asarray(oracle.log_likelihood_history(histories[target], k))
                span = np.arange(start, min(start + 256, len(labels)))
                logs[i, span // maximum, span % maximum, k] = lo
    return np.exp(logs - logs.max(axis=-1, keepdims=True))


def fit_weights(likelihoods, settings):
    size, states = likelihoods.shape[-2:]
    weight = np.full(likelihoods.shape[:-2] + (states,), 1.0 / states)
    alpha = settings["pseudocount"]
    for iteration in range(1, settings["max_iterations"] + 1):
        post = likelihoods * weight[..., None, :]
        post /= post.sum(axis=-1, keepdims=True)
        nxt = (post.sum(axis=-2) + alpha) / (size + states*alpha)
        change = np.abs(nxt - weight).max(axis=-1)
        weight = nxt
        if change.max() <= settings["tolerance"]:
            break
    return weight, change, iteration


def _many_distances(transformed, pairs, device):
    leading = transformed.shape[:-3]
    anchors, draws, features = transformed.shape[-3:]
    panels = int(np.prod(leading))
    offsets = anchors * np.arange(panels)[:, None]
    i, j = ((offsets + index).ravel() for index in pairs)
    values = trajectory_energy_distance_pairs(transformed.reshape(-1, draws, features), i, j, device=device)
    return values.reshape(*leading, -1).astype(np.float32)


def calculate(bank, settings, allocations, device, *, calibration=False):
    repetitions, votes = settings["B"], settings["vote_clouds"]
    maximum_m, maximum_r = (max(column) for column in zip(*allocations))
    likelihoods = historical_likelihoods(bank, maximum_m, repetitions)
    cloud_count = 2*votes if calibration else votes + 1
    n = len(bank.histories)
    dist, pooled, weights_out, change_out, iterations = {}, {}, {}, {}, {}
    for m in sorted({m for m, _ in allocations}):
        weight, change, iteration = fit_weights(likelihoods[:, :, :m], settings["EM"])
        weights_out[m], change_out[m], iterations[m] = weight, change, iteration
        sampled = np.empty((repetitions, cloud_count, n, maximum_r, bank.oracle.T, bank.oracle.D), dtype=np.float32)
        for b in range(repetitions):
            for i in range(n):
                sampled[b, :, i] = bank.draw(i, cloud_count * maximum_r, "finite_future", b,
                                             weights=weight[i, b]).reshape(cloud_count, maximum_r, bank.oracle.T, bank.oracle.D)
        z = transform_trajectories(sampled, bank.scales, TRAJECTORY)
        del sampled
        for _, r in [pair for pair in allocations if pair[0] == m]:
            selected = z[..., :r, :]
            dist[m, r] = _many_distances(selected, bank.pairs, device)
            if not calibration:
                pool = selected[:, :votes].transpose(0, 2, 1, 3, 4).reshape(repetitions, n, votes*r, -1)
                pooled[m, r] = _many_distances(pool, bank.pairs, device)
    out = dict(
        allocation=np.asarray(allocations), distance=np.stack([dist[p] for p in allocations]),
        M_levels=np.asarray(sorted(weights_out)), fitted_weights=np.stack([weights_out[m] for m in sorted(weights_out)]),
        em_last_change=np.stack([change_out[m] for m in sorted(weights_out)]),
        em_iterations=np.asarray([iterations[m] for m in sorted(weights_out)]),
        history_stream_roots=np.asarray([str(role_seed(bank.key, "finite_history", i)) for i in range(n)]),
        future_stream_roots=np.asarray([[str(role_seed(bank.key, "finite_future", b, i)) for i in range(n)]
                                        for b in range(repetitions)]),
    )
    if not calibration:
        out["hard_pooled"] = np.stack([pooled[p] for p in allocations])
    return out


def pair_to_triplets(pairs, anchors):
    index = np.zeros((anchors, anchors), dtype=np.intp)
    index[pairs] = index[pairs[::-1]] = np.arange(len(pairs[0]))
    i, j, k = within_triplets(np.zeros(anchors, dtype=np.int8))
    return np.stack((i, j, k)), index[i, j], index[i, k]


def margins(distances, left, right):
    return distances[..., right] - distances[..., left]


def feature_from_repeat_gaps(gaps, settings):
    return np.clip(gaps.mean(axis=-2) / np.maximum(gaps.std(axis=-2, ddof=1) / np.sqrt(gaps.shape[-2]),
                                                  settings["ranking"]["feature_floor"]),
                   -settings["ranking"]["feature_clip"], settings["ranking"]["feature_clip"])


def votes_and_scores(gaps, pooled_gaps, settings, slope):
    votes = settings["vote_clouds"]
    input_clouds = gaps[..., :votes, :]
    mean_vote = half_vote(input_clouds).mean(axis=-2)
    majority = half_vote(mean_vote-.5)
    eps = settings["epsilon"]
    return {
        "Hard Ranking": half_vote(pooled_gaps),
        "Fixed Smoothing": eps + (1 - 2*eps) * majority,
        "MC-POS": mean_vote,
        "MC-POS + Soft-BCE": expit(slope * feature_from_repeat_gaps(input_clouds, settings)),
    }
