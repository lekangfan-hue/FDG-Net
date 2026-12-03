"""Phase 3 unit tests: Hard/Soft/Confidence-weighted ranking behavior at q~0.5 and q~0/1, finite gradients."""

from __future__ import annotations

import torch

from fdgnet.v2_2.losses.soft_ranking import SoftRankingLoss
from fdgnet.v2_2.losses.uncertainty_aware_fdar import UncertaintyAwareFDARLoss
from fdgnet.v2_2.metrics.ranking_confidence import confidence_weight_map


def test_confidence_weight_behavior_at_boundaries() -> None:
    q = torch.tensor([0.0, 0.5, 1.0, 0.25, 0.75], dtype=torch.float32)
    for mode in ("linear", "quadratic", "entropy", "threshold"):
        w = confidence_weight_map(q, mode=mode)
        assert torch.isclose(w[1], torch.tensor(0.0), atol=1e-5), f"{mode} failed at q=0.5"
        assert w[0] > 0.99 and w[2] > 0.99, f"{mode} failed at q=0/1"
        assert torch.all(w >= 0.0) and torch.all(w <= 1.0001)


def test_soft_and_weighted_ranking_gradients_finite() -> None:
    torch.manual_seed(42)
    B, D, R = 16, 32, 20
    z = torch.randn(B, D, requires_grad=True)
    # Build synthetic MC distance replicates with clear separation for half pairs, noise for others
    base_d = torch.cdist(torch.randn(B, 4), torch.randn(B, 4))
    base_d = 0.5 * (base_d + base_d.T)
    base_d.fill_diagonal_(0.0)
    reps = torch.clamp(base_d[None, :, :] + 0.25 * torch.randn(R, B, B), min=0.0)

    for mode in ("uniform", "linear", "quadratic", "entropy", "threshold"):
        z.grad = None
        crit = SoftRankingLoss(temperature=0.25, weight_mode=mode, triplets_per_batch=128)
        out = crit(z, reps)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        assert z.grad is not None and torch.all(torch.isfinite(z.grad))


def test_ambiguous_triplets_get_zero_weight_under_weighted_soft_ranking() -> None:
    # Make all R replicates identical distances => every triplet ties => q_hat == 0.5 => linear weight == 0
    B, D, R = 8, 16, 10
    z = torch.randn(B, D, requires_grad=True)
    reps = torch.ones(R, B, B)
    crit = SoftRankingLoss(temperature=0.25, weight_mode="linear", triplets_per_batch=64)
    out = crit(z, reps)
    assert float(out["mean_weight"].item()) < 1e-6
    assert float(out["loss"].item()) < 1e-6


def test_uncertainty_aware_fdar_loss_hard_and_soft_modes() -> None:
    torch.manual_seed(7)
    B, D, R = 12, 32, 10
    z = torch.randn(B, D, requires_grad=True)
    pred_desc = {"temporal": torch.randn(B, 4, requires_grad=True)}
    targ_desc = {"temporal": torch.randn(B, 4)}
    w1 = torch.rand(B, B)
    w1 = 0.5 * (w1 + w1.T)
    w1.fill_diagonal_(0.0)
    reps = torch.clamp(w1[None, :, :] + 0.1 * torch.randn(R, B, B), min=0.0)

    for mode in ("hard", "soft"):
        crit = UncertaintyAwareFDARLoss(ranking_mode=mode, lambda_token=1.0, lambda_rank=1.0, lambda_dist=0.05)
        res = crit({"embedding": z, "descriptors": pred_desc}, targ_desc, w1, dist_reps_batch=reps)
        assert torch.isfinite(res["total_loss"])
        res["total_loss"].backward(retain_graph=True)
        assert torch.all(torch.isfinite(z.grad))
