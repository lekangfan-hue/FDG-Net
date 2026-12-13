import itertools

import numpy as np
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from fdgnet.rag_net.evaluation import evaluate, SCOPES


def test_subset_metrics_match_reference_with_duplicate_scores():
    rng = np.random.default_rng(4421)
    n = 168
    truth = rng.choice([-1, 1], n)
    truth[0] = 0
    y = rng.choice([-1, 0, 1], (2, n))
    w = rng.choice([0, .2, .5, .9, 1], (2, n))
    risk = rng.integers(0, 6, n) / 5
    bins = np.arange(n) % 4
    stable = rng.random(n) > .2
    rows = evaluate(y, w, truth, risk, np.zeros(n), bins, stable)
    assert tuple(row["scope"] for row in rows) == SCOPES
    for row, keep in zip(rows, [np.ones(n, bool), stable, bins == 0, (bins == 0) & stable,
                                bins == 1, bins == 2, bins == 3]):
        valid = keep & (truth != 0) & (y != 0)
        e = (y != truth)[valid]
        wt = w[valid]
        assert row["auroc"] == pytest.approx(roc_auc_score(e, 1 - wt))
        assert row["auprc"] == pytest.approx(average_precision_score(e, 1 - wt))
        assert row["spearman"] == pytest.approx(spearmanr(wt, np.tile(risk, (2, 1))[valid]).statistic)
        assert row["risk_100"] == pytest.approx(e.mean())
        assert sum(row[f"bin{i}_n"] for i in range(5)) == len(e)
        assert sum(row[f"bin{i}_errors"] for i in range(5)) == e.sum()
        assert row["high_error_rate"] == pytest.approx(e[wt >= .9].mean())
        assert row["n_high"] == (wt >= .9).sum()
        assert row["n_triplets"] == valid.any(axis=0).sum()
        per_triplet = (w * valid).sum(axis=0)
        assert row["ess"] == pytest.approx(per_triplet.sum() ** 2 / (per_triplet @ per_triplet))


def test_exact_tie_averaged_risk_curve_and_ess():
    w = np.array([[.9, .9, .9, .4, .4]])
    truth = np.ones(5)
    y = np.array([[-1, 1, 1, -1, 1]])
    args = [truth, np.zeros(5), np.zeros(5), np.zeros(5), np.ones(5, bool)]
    one = evaluate(y, w, *args)[0]
    duplicate = evaluate(np.vstack((y, y)), np.vstack((w, w)), *args)[0]
    assert one["ess"] == pytest.approx(duplicate["ess"])
    curves = []
    for i, j in itertools.product(itertools.permutations(range(3)), itertools.permutations([3, 4])):
        curves.append(np.cumsum(y[0, list(i+j)] != 1) / np.arange(1, 6))
    assert one["aurc"] == pytest.approx(np.mean(curves))
    assert one["risk_20"] == pytest.approx(1 / 3)
    assert one["risk_80"] == pytest.approx(np.mean(curves, axis=0)[3])


def test_zero_weights_and_empty_strata_preserve_undefined_values():
    all_rows = evaluate([[0, -1, 1]], [[1, 0, 0]], [1]*3, [.7, .3, .4], [0]*3, [0]*3, [False]*3)
    row = all_rows[0]
    assert row["n_triplets"] == row["n_terms"] == 2
    assert row["n_high"] == row["ess"] == row["triplet_coverage"] == 0
    assert row["auroc"] == row["auprc"] == row["aurc"] == .5
    assert all(np.isnan(row[k]) for k in ("spearman", "weighted_error", "high_error_rate"))
    assert np.isnan(all_rows[1]["aurc"])
    assert np.isnan(all_rows[1]["risk_100"])
    assert all_rows[1]["n_terms"] == 0
    with pytest.raises(ValueError):
        evaluate([[1]], [[np.nan]], [1], [.5], [0], [2], [True])
