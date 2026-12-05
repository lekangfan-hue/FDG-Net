"""UCOGL (Uncertainty-Calibrated Ordinal Geometry Learning) final validation package.

Independent namespace preserving all historical V1, V2, V2.1, V2.2, and V2.2.1 modules strictly read-only.
"""

from fdgnet.ucogl.distances import (
    TrajectoryMapConfig,
    compute_distance_matrix,
    compute_pairwise_distances,
    trajectory_energy_distance_matrix,
    trajectory_energy_distance_pairs,
    transform_trajectories,
)
from fdgnet.ucogl.losses import UCOGL_METHODS, UCOGLObjective
from fdgnet.ucogl.mc_supervision import (
    compute_pooled_and_replicate_distances,
    estimate_triplet_reliability,
    hoeffding_lower_bound,
)

__all__ = [
    "TrajectoryMapConfig",
    "UCOGL_METHODS",
    "UCOGLObjective",
    "compute_distance_matrix",
    "compute_pairwise_distances",
    "compute_pooled_and_replicate_distances",
    "estimate_triplet_reliability",
    "hoeffding_lower_bound",
    "trajectory_energy_distance_matrix",
    "trajectory_energy_distance_pairs",
    "transform_trajectories",
]
