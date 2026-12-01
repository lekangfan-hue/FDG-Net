"""Oracle conditional sampling, descriptors, empirical W1, and versioned caching."""

from fdgnet.oracle.conditional_sampler import OracleConditionalSampler
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors, compute_oracle_descriptors
from fdgnet.oracle.empirical_w1 import (
    compute_oracle_w1,
    compute_pairwise_w1_matrix,
    sinkhorn_w1_from_cost,
)
from fdgnet.oracle.oracle_cache import (
    OracleBundle,
    OracleSplitData,
    build_cache_signature,
    get_or_build_oracle_bundle,
)
from fdgnet.oracle.path_metric import compute_variable_scales, pairwise_trajectory_cost

__all__ = [
    "OracleConditionalSampler",
    "compute_oracle_descriptors",
    "compute_batch_oracle_descriptors",
    "compute_oracle_w1",
    "compute_pairwise_w1_matrix",
    "sinkhorn_w1_from_cost",
    "OracleBundle",
    "OracleSplitData",
    "build_cache_signature",
    "get_or_build_oracle_bundle",
    "compute_variable_scales",
    "pairwise_trajectory_cost",
]
