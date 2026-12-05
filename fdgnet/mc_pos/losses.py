"""Matched BCE controls for MC-POS and the historical UCOGL weighting arm."""

import torch
from torch.nn import functional as F

from fdgnet.ucogl.mc_supervision import hoeffding_lower_bound
from .soft_ordinal import half_vote, repeat_probability


ORDINAL_METHODS = ("hard", "majority", "smoothing", "gap", "mc_pos", "ucogl")


def ordinal_targets(method, pooled_margin, repeat_margins, *, epsilon=0.1, gap_scale=1.0, gamma=0.5, delta=0.2):
    if method == "hard":
        label = half_vote(pooled_margin)
        return label, torch.ones_like(label)
    probability = repeat_probability(repeat_margins)
    if method in ("majority", "smoothing"):
        label = half_vote(probability - 0.5)
        if method == "smoothing":
            if not 0 <= epsilon < 0.5:
                raise ValueError("epsilon must be in [0, 0.5)")
            label = epsilon + (1.0 - 2.0 * epsilon) * label
    elif method == "gap":
        if gap_scale <= 0:
            raise ValueError("gap scale must be positive")
        label = torch.sigmoid(repeat_margins.mean(dim=0) / gap_scale)
    elif method in ("mc_pos", "ucogl"):
        label = probability
    else:
        raise ValueError(f"Unknown ordinal method: {method}")
    if method == "ucogl":
        q = torch.maximum(probability, 1.0 - probability)
        lower = hoeffding_lower_bound(q, n_reps=repeat_margins.shape[0], delta=delta)
        return label, (2.0 * lower - 1.0).pow(gamma)
    return label, torch.ones_like(label)


def ordinal_bce(logits, targets, weights=None):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return loss.mean() if weights is None else (weights * loss).mean()
