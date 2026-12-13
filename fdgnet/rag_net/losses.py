"""Shared one- or two-direction ordinal loss. None denotes a skipped batch."""
import torch
from torch.nn import functional as F


def ranking_loss(gaps, labels, weights, temperature, eps=1e-12):
    if temperature <= 0 or eps <= 0:
        raise ValueError("Positive temperature and epsilon required")
    if labels.shape != weights.shape or labels.shape[:-2]+labels.shape[-1:] != gaps.shape:
        raise ValueError("Expected [..., directions, triplets] and [..., triplets]")
    y, w = labels.detach(), weights.detach()
    if not ((y.abs() == 1) | (y == 0)).all() or not ((w >= 0) & (w <= 1)).all():
        raise ValueError("Invalid labels or weights")
    w = w.masked_fill(y == 0, 0.)
    mass = w.sum()
    if mass.item() == 0:
        return None
    cost = F.softplus(-y * gaps.unsqueeze(-2) / temperature)
    return (w * cost).sum() / mass.clamp_min(eps)


def rag_ranking_loss(gaps, y1, y2, w12, w21, temperature, eps=1e-12):
    return ranking_loss(gaps, torch.stack([y1,y2], -2), torch.stack([w12,w21], -2),
                        temperature, eps)
