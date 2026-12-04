"""V2.2.1 evaluation suite: pre-registered geometry metrics, retrieval metrics, and seed-level statistical tests."""

from fdgnet.v2_2_1.evaluation.geometry_metrics import compute_v221_geometry_metrics
from fdgnet.v2_2_1.evaluation.retrieval_metrics import evaluate_retrieval_predictions
from fdgnet.v2_2_1.evaluation.statistical_tests import (
    format_p,
    holm_adjust,
    seed_level_bootstrap_ci,
    seed_level_paired_test,
)

__all__ = [
    "compute_v221_geometry_metrics",
    "evaluate_retrieval_predictions",
    "format_p",
    "holm_adjust",
    "seed_level_bootstrap_ci",
    "seed_level_paired_test",
]
