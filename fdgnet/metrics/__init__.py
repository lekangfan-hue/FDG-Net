"""Evaluation metrics package exports."""

from fdgnet.metrics.descriptor_metrics import compute_descriptor_metrics
from fdgnet.metrics.local_w1 import compute_local_w1_at_k
from fdgnet.metrics.precision_at_k import compute_precision_at_k
from fdgnet.metrics.spearman import (
    compute_spearman_geometry,
    paired_bootstrap_ci,
    pairwise_embedding_distances,
)

__all__ = [
    "compute_descriptor_metrics",
    "compute_local_w1_at_k",
    "compute_precision_at_k",
    "compute_spearman_geometry",
    "paired_bootstrap_ci",
    "pairwise_embedding_distances",
]
