"""One training replication per call, with one scalar weight per signed gap."""
import numpy as np
from fdgnet.mc_pos.mc_sampling import stream_seed
from .reliability import shuffle_pairs
from .variance_attribution import statistics

LEVELS = ("anchor", "panel", "mechanism", "global")
METHODS = ("U-Hard", "U-Variance", *(x.title()+"-Shuffle" for x in LEVELS))
COMPONENTS = ("mechanism", "panel", "anchor", "triplet")


def groups(valid, mechanism, panel, anchor, level):
    """Return flat positions in canonical within-group order, ignoring invalid terms."""
    columns = (mechanism, panel, anchor)[:3-LEVELS.index(level)]
    idx = np.flatnonzero(valid)
    if not len(idx):
        return
    if not columns:
        yield (), idx
        return
    keys = [np.broadcast_to(col, valid.shape).ravel() for col in columns]
    idx = idx[np.lexsort(tuple(col[idx] for col in reversed(keys)))]
    split = np.flatnonzero(np.logical_or.reduce([col[idx][1:] != col[idx][:-1] for col in keys]))+1
    for group in np.split(idx, split):
        yield tuple(col[group[0]] for col in keys), group


def hierarchical_shuffle(native_weights, valid_mask, mechanism_ids, panel_ids, anchor_ids, level, seed):
    """seed is (master seed, data replication). Indices map target to source."""
    valid = np.asarray(valid_mask, bool)
    w = np.asarray(native_weights, float)
    if w.shape != valid.shape or w.ndim != 2 or not valid.any():
        raise ValueError("Expected a single nonempty panel by triplet matrix")
    if not np.isfinite(w).all() or (w < 0).any() or (w > 1).any() or w[~valid].any():
        raise ValueError("Invalid weights")
    source = np.arange(w.size)
    roots = []
    for key, idx in groups(valid, mechanism_ids, panel_ids, anchor_ids, level):
        root = stream_seed("phase6", *seed, level, *key)
        roots.append(str(root))
        rng = np.random.default_rng(root)
        if level == "anchor":
            # A single V1.1 group with its own stream. Shuffle source IDs for exact replay.
            source[idx] = shuffle_pairs(idx[None], np.full(len(idx), key[-1]), rng,
                                        np.ones(len(idx), bool))[0]
        else:
            source[idx] = rng.permutation(idx)
    return w.ravel()[source].reshape(w.shape), source.reshape(w.shape), roots


def validate(w, shuffled, source, valid, ids, level):
    np.testing.assert_array_equal(np.sort(source.ravel()), np.arange(w.size))
    np.testing.assert_array_equal(w.ravel()[source], shuffled)
    np.testing.assert_array_equal(source[~valid], np.flatnonzero(~valid))
    assert not shuffled[~valid].any()
    unchanged = count = 0
    for _, idx in groups(valid, *ids, level):
        count += 1
        np.testing.assert_array_equal(np.sort(source.ravel()[idx]), idx)
        a, b = w.ravel()[idx], shuffled.ravel()[idx]
        np.testing.assert_array_equal(np.sort(a), np.sort(b))
        unchanged += int(np.array_equal(a,b))
    np.testing.assert_array_equal(np.sort(w[valid]), np.sort(shuffled[valid]))
    assert statistics(w.ravel()) == statistics(shuffled.ravel())
    return dict(groups=count, unchanged_groups=unchanged,
                changed_fraction=float((w[valid] != shuffled[valid]).mean()))


def decompose(w, valid, ids):
    """Orthogonal nested projections under the empirical distribution of valid terms."""
    w = np.asarray(w, float)
    if not valid.any():
        raise ValueError("Empty supervision")
    parent = np.full_like(w, w[valid].mean())
    total = np.square(w[valid] - parent[valid]).sum()
    ss, means = {}, {}
    for level in COMPONENTS:
        current = w.copy()
        if level != "triplet":
            for key, idx in groups(valid, *ids, level):
                current.flat[idx] = value = w.ravel()[idx].mean()
                means[key] = (len(idx),value)
        ss[level] = np.square(current[valid]-parent[valid]).sum()
        parent = current
    np.testing.assert_allclose(sum(ss.values()), total, rtol=1e-12, atol=1e-14)
    return dict(total_ss=total, **ss), means


def batch_stats(weights, order, mechanism):
    """Use the actual float32 training weights, accumulating diagnostics in float64."""
    w = np.asarray(weights, np.float32).astype(float)[order]
    panel_mass = w.sum(-1)
    total = panel_mass.sum(-1)
    if not (total > 0).all():
        raise ValueError("Empty batch")
    square = np.square(w).sum((1,2))
    shares = panel_mass / total[:,None]
    rho = np.stack([(shares * (mechanism[order] == m)).sum(1)
                    for m in np.unique(mechanism)], axis=1)
    np.testing.assert_allclose(rho.sum(1), 1)
    return dict(total=total, square=square, ess=total**2/square,
                coverage=(w>0).mean((1,2))), shares, rho
