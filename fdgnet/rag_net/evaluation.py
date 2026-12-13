"""Evaluation-only diagnostics for ranking supervision, with tied scores kept together.

Each non-tied directional term has unit mass for discrimination and risk.
The two directions are measurements of the same triplet. ESS uses their pooled
weights. None of the rows returned here represent independent replicates.
"""

import numpy as np

SCOPES = ("all", "stable", "Near-tie", "Stable Near-tie",
          "Small-gap", "Medium-gap", "Large-gap")
_COVERAGES = np.arange(10, 101, 10)


def _ratio(a, b, default=np.nan):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)),
                                       default, dtype=np.float64), where=b != 0)


def _groups(x):
    """Sorted positions, tie starts and tie-group indices in sorted order."""
    order = x.argsort(kind="stable")
    values = x[order]
    change = values[1:] != values[:-1]
    return order, np.r_[0, np.flatnonzero(change) + 1], np.r_[0, change.cumsum()]


def _ranks(count, group, n):
    # Centered midrank of each element in each subset, in sorted order.
    return (count.cumsum(axis=1) - .5 * (count + n[:, None]))[:, group]


def _ranking_columns(mask, weight, error, risk, n, n_err):
    # Sort once for all seven overlapping subsets. High weights are retained
    # first. The positive class in the ROC and PR calculations is an error.
    index, starts, group = _groups(-weight)
    selected = mask[:, index]
    size = np.add.reduceat(selected, starts, axis=1)
    wrong = np.add.reduceat(selected & error[index], starts, axis=1)
    correct = size - wrong
    cum_correct = correct.cumsum(axis=1)
    concordant = (wrong * (cum_correct - .5 * correct)).sum(axis=1)
    roc = _ratio(concordant, n_err * (n - n_err))
    # Non-interpolated average precision at distinct 1-weight thresholds.
    tp = n_err[:, None] - wrong.cumsum(axis=1) + wrong
    predicted = n[:, None] - size.cumsum(axis=1) + size
    ap = _ratio((wrong * _ratio(tp, predicted, 0)).sum(axis=1), n_err)

    # Replace each tied block by its mean error. This is the exact expectation
    # over random permutations within the block, including fractional errors.
    expected = _ratio(wrong, size, 0)[:, group]
    rank = selected.cumsum(axis=1)
    cumulative = (expected * selected).cumsum(axis=1)
    risks = _ratio(cumulative, rank, 0)
    aurc = _ratio((risks * selected).sum(axis=1), n)
    # Right-endpoint empirical risk at the smallest prefix covering >= p%.
    at_rank = np.full((len(mask), len(weight) + 1), np.nan)
    rows, cols = np.nonzero(selected)
    at_rank[rows, rank[rows, cols]] = risks[rows, cols]
    k = (n[:, None] * _COVERAGES + 99) // 100
    curve = np.take_along_axis(at_rank, k, axis=1)

    # Spearman on the original weight, not its complement. Repeat-risk ties
    # receive midranks within the subset (including repeated directions).
    rank_w = np.empty_like(expected)
    rank_w[:, index] = -_ranks(size, group, n)
    ri, rs, rg = _groups(risk)
    rank_r = np.empty_like(expected)
    rank_r[:, ri] = _ranks(np.add.reduceat(mask[:, ri], rs, axis=1), rg, n)
    rank_r *= mask
    rank_w *= mask
    rho = _ratio((rank_w * rank_r).sum(axis=1),
                 np.sqrt((rank_w ** 2).sum(axis=1) * (rank_r ** 2).sum(axis=1)))
    return {"auroc": roc, "auprc": ap, "aurc": aurc, "spearman": rho,
            **{f"risk_{p}": col for p, col in zip(_COVERAGES, curve.T)}}


def evaluate(y, w, truth, repeat_risk, bias, bins, stable):
    """Return seven rows of panel statistics for one method and one budget.

    y, w have shape (directions, triplets), where directions is one or two.
    The remaining inputs have one value per triplet. bins and stable are
    frozen evaluation strata. Tied labels, and triplets without an Oracle
    direction, are excluded. Undefined rates and correlations are NaN.
    """
    y = np.asarray(y)
    w = np.asarray(w, dtype=np.float64)
    truth, risk, bias, bins = map(np.asarray, (truth, repeat_risk, bias, bins))
    stable = np.asarray(stable, dtype=bool)
    if y.ndim != 2 or y.shape[0] not in (1, 2) or not y.shape[1] or w.shape != y.shape:
        raise ValueError("Expected y and w of shape (1 or 2, Q), Q > 0")
    if any(x.shape != (y.shape[1],) for x in (truth, risk, bias, bins, stable)):
        raise ValueError("Expected one reference or diagnostic value per triplet")
    if not (np.isfinite(w).all() and w.min() >= 0 and w.max() <= 1
            and np.isfinite(risk).all() and risk.min() >= 0 and risk.max() <= 1
            and np.isfinite(bias).all()):
        raise ValueError("Weights and risks must lie in [0,1] and bias must be finite")
    if not (((y == 0) | (np.abs(y) == 1)).all() and
            ((truth == 0) | (np.abs(truth) == 1)).all() and
            ((bins == 0) | (bins == 1) | (bins == 2) | (bins == 3)).all()):
        raise ValueError("Expected signs and the four frozen gap bins")

    strata = np.stack((np.ones_like(stable), stable, bins == 0, stable & (bins == 0),
                       bins == 1, bins == 2, bins == 3))
    valid = (y != 0) & (truth != 0)
    triplet_mask = strata & valid.any(axis=0)
    mask = (strata[:, None, :] & valid).reshape(len(strata), -1)
    weight = w.ravel()
    error = (y != truth).ravel()
    n_q = triplet_mask.sum(axis=1)
    n = mask.sum(axis=1)
    n_err = (mask & error).sum(axis=1)
    high = mask & (weight >= .9)
    high_n = high.sum(axis=1)
    high_err = (high & error).sum(axis=1)
    pooled = triplet_mask * (w * valid).sum(axis=0)
    total = pooled.sum(axis=1)
    ess = _ratio(total ** 2, (pooled ** 2).sum(axis=1), 0)
    columns = dict(
        n_triplets=n_q, n_terms=n, n_errors=n_err, error_rate=_ratio(n_err, n),
        excluded_terms=strata.sum(axis=1) * y.shape[0] - n,
        ess=ess, ess_fraction=_ratio(ess, n_q),
        nonzero_fraction=_ratio((mask & (weight > 0)).sum(axis=1), n),
        triplet_coverage=_ratio((pooled > 0).sum(axis=1), n_q),
        n_high=high_n, high_errors=high_err, high_error_rate=_ratio(high_err, high_n),
        high_error_fraction=_ratio(high_err, n), weight_mean=_ratio(total, n),
        weighted_error=_ratio((mask * (weight * error)).sum(axis=1), total),
        bias_mean=_ratio((triplet_mask * bias).sum(axis=1), n_q),
        abs_bias=_ratio((triplet_mask * np.abs(bias)).sum(axis=1), n_q),
    )
    columns.update(_ranking_columns(mask, weight, error, np.tile(risk, y.shape[0]), n, n_err))
    # Five fixed-width bins [0,.2), ..., [.8,1], never data-dependent quantiles.
    band = np.minimum((weight * 5).astype(int), 4)
    for i in range(5):
        m = mask & (band == i)
        count, mistakes = m.sum(axis=1), (m & error).sum(axis=1)
        columns[f"bin{i}_n"] = count
        columns[f"bin{i}_errors"] = mistakes
        columns[f"bin{i}_rate"] = _ratio(mistakes, count)
    return [dict(scope=scope, **dict(zip(columns, vals)))
            for scope, vals in zip(SCOPES, zip(*(x.tolist() for x in columns.values())))]
