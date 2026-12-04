"""V2.2.1 Oracle suite: Posterior-mixture sampling, Debiased Sinkhorn & multi-metric distances, Mixture W1 reference."""

from fdgnet.v2_2_1.oracle.distance_estimation import (
    debiased_sinkhorn_pairs,
    energy_distance_pairs,
    estimate_median_bandwidth,
    exact_w1_pair,
    exact_w1_pairs,
    make_fixed_unit_projections,
    rbf_mmd_pairs,
    sliced_w1_pairs,
)
from fdgnet.v2_2_1.oracle.mixture_w1_reference import (
    OracleReferenceResult,
    build_oracle_mixture_reference,
    posterior_euclidean_matrix,
    posterior_hellinger_matrix,
)
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    MECHANISM_NAMES,
    RegimeSwitchingVAROracle,
    build_v221_oracle,
    compute_exact_posterior,
    sample_posterior_mixture_futures,
)

__all__ = [
    "MECHANISM_NAMES",
    "OracleReferenceResult",
    "RegimeSwitchingVAROracle",
    "build_oracle_mixture_reference",
    "build_v221_oracle",
    "compute_exact_posterior",
    "debiased_sinkhorn_pairs",
    "energy_distance_pairs",
    "estimate_median_bandwidth",
    "exact_w1_pair",
    "exact_w1_pairs",
    "make_fixed_unit_projections",
    "posterior_euclidean_matrix",
    "posterior_hellinger_matrix",
    "rbf_mmd_pairs",
    "sample_posterior_mixture_futures",
    "sliced_w1_pairs",
]
