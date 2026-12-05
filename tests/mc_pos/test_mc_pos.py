import subprocess

import numpy as np
import pandas as pd
import pytest
import torch

from experiments.mc_pos_final.common import BASELINE, ROOT, read_config, select_on_validation
from experiments.mc_pos_final.stats import exact_sign_flip, paired
from fdgnet.mc_pos.calibration import probability_metrics
from fdgnet.mc_pos.losses import ordinal_bce, ordinal_targets
from fdgnet.mc_pos.mc_sampling import Allocation, draw, repeat_matrices, split_anchors, stream_seed
from fdgnet.mc_pos.soft_ordinal import half_vote, repeat_probability


@pytest.fixture
def small():
    cfg = read_config("method")
    cfg["dataset"].update(train_groups=1, validation_groups=1, test_groups=1, anchors_per_group=4)
    return cfg


def test_probability_range_and_half_vote():
    margins = torch.tensor([[-1.0, 0.0, 0.0], [1.0, 0.0, 9.0], [2.0, 0.0, -1.0]])
    torch.testing.assert_close(half_vote(margins[0]), torch.tensor([0.0, .5, .5]))
    p = repeat_probability(margins)
    assert torch.all((0 <= p) & (p <= 1))
    assert p[1] == 0.5


@pytest.mark.parametrize("r,m", [(0, 4), (3, 0), (True, 4), (2, 2.5)])
def test_bad_allocations(r, m):
    with pytest.raises(ValueError):
        Allocation(r, m)


def test_equal_budget_partitions_and_repeatability(small):
    o, arrays, scales = split_anchors("gaussian_var", 11500, small)
    a = arrays["train"]
    groups = a["group_id"]
    first = draw(o, a, 16, "simulation", 1)
    np.testing.assert_array_equal(first, draw(o, a, 16, "simulation", 1))
    assert not np.array_equal(first, draw(o, a, 16, "simulation", 2))
    for r, m in ((2, 8), (4, 4)):
        budget = Allocation(r, m)
        assert budget.B == 16
        matrices = repeat_matrices(first, groups, scales, budget, torch.device("cpu"))
        assert matrices.shape == (r, 4, 4)
        assert not np.array_equal(matrices[0], matrices[1])
        merged = first.reshape(len(a["history_raw"]), r, m, *first.shape[2:]).reshape(first.shape)
        np.testing.assert_array_equal(merged, first)
        with pytest.raises(ValueError):
            repeat_matrices(first[:, :-1], groups, scales, budget, torch.device("cpu"))


def test_all_label_constructions_and_weight_isolation():
    margins = torch.tensor([[1.0, 1, 1], [0, 1, -1], [-1, -1, 1], [0, 1, -1]])
    points = torch.tensor([-1.0, 0.0, 1.0])
    expected = {"hard": [0, .5, 1], "majority": [.5, 1, .5], "smoothing": [.5, .9, .5], "mc_pos": [.5, .75, .5]}
    for method, truth in expected.items():
        label, w = ordinal_targets(method, points, margins)
        torch.testing.assert_close(label, torch.tensor(truth))
        torch.testing.assert_close(w, torch.ones_like(w))
    label, _ = ordinal_targets("gap", points, margins, gap_scale=2)
    torch.testing.assert_close(label, torch.sigmoid(margins.mean(0) / 2))
    label, weights = ordinal_targets("ucogl", points, margins)
    torch.testing.assert_close(label, repeat_probability(margins))
    assert (weights < 1).all()
    mc, w = ordinal_targets("mc_pos", points, margins[:1])
    assert (w == 1).all() and torch.equal(mc, half_vote(margins[0]))
    with pytest.raises(ValueError):
        ordinal_targets("ucogl", points, margins[:1])


def test_bce_stability_and_gradients():
    logits = torch.tensor([-1000.0, 0.0, 1000.0], requires_grad=True)
    loss = ordinal_bce(logits, torch.tensor([1.0, .25, 0.0]))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert (logits.grad.abs() > 0).all()


def test_data_separation_and_pilot_does_not_generate_test(small):
    _, splits, scales = split_anchors("gaussian_var", 11700, small)
    _, pilot, s2 = split_anchors("gaussian_var", 11700, small, include_test=False)
    assert set(pilot) == {"train", "validation"}
    np.testing.assert_array_equal(s2, scales)
    for role in pilot:
        np.testing.assert_array_equal(pilot[role]["history_raw"], splits[role]["history_raw"])
    assert len({stream_seed("gaussian_var", 11700, k, "anchors") for k in splits}) == 3
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        assert not any(np.array_equal(x, y) for x in splits[first]["history_raw"] for y in splits[second]["history_raw"])
    selection = pd.DataFrame({"mechanism": ["a", "a"], "data_seed": [1, 1], "tau": [1., 2.], "validation_spearman": [.3, .1]})
    assert select_on_validation(selection, "tau") == 1
    with pytest.raises(ValueError):
        select_on_validation(selection.assign(test_score=[.1, .9]), "tau")


def test_reference_estimand_and_cluster_exact():
    p = np.array([.5, 1.0])
    score = probability_metrics(p, np.array([[0.0, 1.0], [1.0, 1.0]]))
    assert score == {"probability_mae": 0.0, "brier_score": .125, "ece": 0.0}
    assert exact_sign_flip([1, 1, 1, 1, 1]) == .0625
    result, _ = paired(np.array([[.2, .3], [.4, .5], [.5, .6]]), n_boot=100)
    assert result["n_data_seeds"] == 3 and result["n_train_seeds"] == 2


def test_fixed_budget_selection_uses_validation_only():
    from experiments.mc_pos_final.run_budget_allocation import choose_allocation

    rows = [{"method": "mc_pos", "B": 640, "R": r, "M": m, "data_seed": seed,
             "validation_spearman": value, "within_spearman": -value}
            for r, m, value in ((8, 80, .8), (16, 40, .6)) for seed in (1, 2)]
    frame = pd.DataFrame(rows)
    cfg = {"default": [16, 40], "minimum_validation_gain": .01}
    selected = choose_allocation(frame, cfg)
    assert (selected["R"], selected["M"]) == (8, 80)
    pd.testing.assert_series_equal(pd.Series(selected), pd.Series(choose_allocation(frame.assign(within_spearman=[3, -9, 7, 5]), cfg)))


def test_retrieval_distinguishes_global_agreement_from_top_k():
    from experiments.mc_pos_final.run_retrieval_diagnosis import geometry, neighbors, embedding_health

    energy = np.broadcast_to(np.arange(1, 17, dtype=float), (3, 16))
    learned = energy.copy()
    learned[:, :4] = learned[:, :4][:, ::-1]
    ranks = geometry(learned, energy, 4)
    assert ranks["global_spearman"] > .9
    assert ranks["top_k_region_spearman"] == pytest.approx(-1.0)
    assert neighbors(learned, energy, 2)["precision_at_k"] == 0
    orig = np.eye(4)
    collapsed = np.zeros_like(orig)
    assert embedding_health(collapsed, collapsed, np.zeros((4, 4)), 2)["near_duplicate_pair_rate"] == 1.
    assert embedding_health(orig, orig, np.ones((4, 4)), 2)["embedding_effective_rank"] > 1.


def test_writes_are_isolated_from_historical_results():
    historical = ["fdgnet/ucogl", "reports/ucogl_final_validation", "outputs/ucogl_final_validation",
                  "configs/ucogl_final_validation", "experiments/ucogl_final_validation"]
    subprocess.run(["git", "diff", "--quiet", BASELINE, "--", *historical], cwd=ROOT, check=True)
