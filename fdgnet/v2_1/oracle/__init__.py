"""V2.1 Oracle package exports."""

from fdgnet.v2_1.oracle.mc_convergence import (
    MC_STREAM_OFFSETS,
    evaluate_null_same_distribution_w1,
    evaluate_sinkhorn_regularization_convergence,
    get_mc_stream_seed,
    run_mechanism_mc_convergence,
)
from fdgnet.v2_1.oracle.trajectory_heavytail import (
    HeavyTailOracleSpec,
    TrajectoryHeavyTailOracle,
    compute_heavy_tail_diagnostics,
)
from fdgnet.v2_1.oracle.trajectory_multimodal import (
    TrajectoryMultimodalOracle,
    TrajectoryMultimodalSpec,
    verify_moment_matching,
)

__all__ = [
    "MC_STREAM_OFFSETS",
    "evaluate_null_same_distribution_w1",
    "evaluate_sinkhorn_regularization_convergence",
    "get_mc_stream_seed",
    "run_mechanism_mc_convergence",
    "HeavyTailOracleSpec",
    "TrajectoryHeavyTailOracle",
    "compute_heavy_tail_diagnostics",
    "TrajectoryMultimodalSpec",
    "TrajectoryMultimodalOracle",
    "verify_moment_matching",
]
