"""V2.1 metrics package exports."""

from fdgnet.v2_1.metrics.conditional_geometry import (
    compute_unified_within_c_geometry,
    extract_within_group_pair_tables,
    pooled_within_c_spearman_from_tables,
)
from fdgnet.v2_1.metrics.hierarchical_bootstrap import (
    hierarchical_bootstrap_group_metric,
    hierarchical_bootstrap_pooled_spearman,
    paired_hierarchical_bootstrap_pooled_spearman,
)
from fdgnet.v2_1.metrics.mc_error import (
    mc_repeat_summary,
    pairwise_matrix_spearman,
    topk_within_group_consistency,
)
from fdgnet.v2_1.metrics.multiple_testing import (
    benjamini_hochberg_correction,
    format_p_value,
    holm_correction,
)
from fdgnet.v2_1.metrics.paired_permutation import paired_group_sign_flip_test

__all__ = [
    "compute_unified_within_c_geometry",
    "extract_within_group_pair_tables",
    "pooled_within_c_spearman_from_tables",
    "hierarchical_bootstrap_group_metric",
    "hierarchical_bootstrap_pooled_spearman",
    "paired_hierarchical_bootstrap_pooled_spearman",
    "mc_repeat_summary",
    "pairwise_matrix_spearman",
    "topk_within_group_consistency",
    "benjamini_hochberg_correction",
    "format_p_value",
    "holm_correction",
    "paired_group_sign_flip_test",
]
