"""V2.2 Uncertainty-Aware FDAR loss modules (M1-M5 canonical comparison suite)."""

from fdgnet.v2_2.losses.soft_ranking import SoftRankingLoss, sample_batch_triplets
from fdgnet.v2_2.losses.uncertainty_aware_fdar import (
    V22_METHOD_SPECS,
    UncertaintyAwareFDARLoss,
)

__all__ = [
    "SoftRankingLoss",
    "UncertaintyAwareFDARLoss",
    "V22_METHOD_SPECS",
    "sample_batch_triplets",
]
