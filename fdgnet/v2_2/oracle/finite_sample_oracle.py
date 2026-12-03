"""Phase 1: Unified 5-Oracle finite-sample anchor bank & independent MC stream generator (MC-A/B/C/D)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

from fdgnet.v2.oracle.conditional_sampler import sample_future_conditional as v2_sample_future_conditional
from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle, OracleSpec
from fdgnet.v2.oracle.state_posterior import compute_state_posterior
from fdgnet.v2_1.oracle.trajectory_heavytail import HeavyTailOracleSpec, TrajectoryHeavyTailOracle
from fdgnet.v2_2.oracle.garch_posterior import StationaryGARCHOracle
from fdgnet.v2_2.oracle.moment_matched_bimodal import build_moment_matched_bimodal_oracle

# Distinct non-overlapping seed offsets guarantee strictly independent random streams for MC-A/B/C/D
MC_POOL_SEED_OFFSETS: Dict[str, int] = {
    "MC-A": 100_000,   # Training distance labels
    "MC-B": 2_000_000, # Validation distance labels
    "MC-C": 4_000_000, # Independent test reference
    "MC-D": 6_000_000, # Repeated sampling stability / uncertainty estimation
}

ORACLE_NAMES = (
    "gaussian_temporal",
    "gaussian_coupling",
    "student_t",
    "garch_clustering",
    "moment_matched_bimodal",
)


def build_v22_oracle(name: str, dependency_mode: str = "joint") -> Any:
    """Instantiate one of the 5 canonical V2.2 Oracles without mutating V2/V2.1 generative parameters."""
    if name == "gaussian_temporal":
        return HistoryStateOracle(OracleSpec(mechanism="temporal", dependency_mode=dependency_mode))
    if name == "gaussian_coupling":
        return HistoryStateOracle(OracleSpec(mechanism="coupling", dependency_mode=dependency_mode))
    if name == "student_t":
        return TrajectoryHeavyTailOracle(HeavyTailOracleSpec(variant="student_t", dependency_mode=dependency_mode))
    if name == "garch_clustering":
        return StationaryGARCHOracle(HeavyTailOracleSpec(variant="garch_clustering", dependency_mode=dependency_mode))
    if name == "moment_matched_bimodal":
        return build_moment_matched_bimodal_oracle(dependency_mode=dependency_mode)
    raise ValueError(f"Unknown V2.2 oracle name: '{name}'. Expected one of {ORACLE_NAMES}")


@dataclass
class AnchorBank:
    """Fixed set of within-condition anchor histories sharing identical external condition C_0."""

    oracle_name: str
    histories: np.ndarray     # [A, H, D]
    conditions: np.ndarray    # [A, q]
    true_states: np.ndarray   # [A]
    posteriors: np.ndarray    # [A, K]
    scales: np.ndarray        # [D] variable-wise standardization scale (estimated on independent pilot)
    pair_i: np.ndarray        # [P] upper-triangle index i
    pair_j: np.ndarray        # [P] upper-triangle index j


def build_fixed_anchor_bank(
    oracle_name: str,
    n_per_state: int = 8,
    seed: int = 42,
    dependency_mode: str = "joint",
) -> AnchorBank:
    """Generate a fixed balanced set of within-condition anchors shared across ALL metrics and MC sizes."""
    oracle = build_v22_oracle(oracle_name, dependency_mode=dependency_mode)
    rng = np.random.default_rng(int(seed) + 17 * (ORACLE_NAMES.index(oracle_name) + 1))

    # Fixed shared condition vector C_0 so ALL anchor pairs are strictly within-condition
    c0 = np.zeros(oracle.q, dtype=np.float32)
    c0[0] = 0.40

    all_h, all_s = [], []
    for k in range(oracle.K):
        h_k = oracle.sample_history(k, int(n_per_state), rng)
        all_h.append(h_k)
        all_s.append(np.full(int(n_per_state), k, dtype=np.int64))
    histories = np.concatenate(all_h, axis=0)
    true_states = np.concatenate(all_s, axis=0)
    n_anchors = histories.shape[0]
    conditions = np.repeat(c0[None, :], n_anchors, axis=0)

    if isinstance(oracle, StationaryGARCHOracle):
        posteriors = oracle.compute_posterior_with_method(histories, method="stationary_marginal")
    elif isinstance(oracle, HistoryStateOracle):
        posteriors = compute_state_posterior(oracle, histories)
    else:
        posteriors = oracle.compute_posterior(histories)

    # Estimate fixed variable-wise standardization scale from an independent pilot draw
    pilot_y = []
    for idx in range(n_anchors):
        if isinstance(oracle, HistoryStateOracle):
            y_p = v2_sample_future_conditional(
                oracle, histories[idx], conditions[idx], n_mc=32, seed=900_000 + idx, posterior=posteriors[idx]
            )
        else:
            y_p = oracle.sample_future_conditional(
                histories[idx], conditions[idx], n_mc=32, seed=900_000 + idx, posterior=posteriors[idx]
            )
        pilot_y.append(y_p)
    pilot_arr = np.concatenate(pilot_y, axis=0)  # [A*32, T, D]
    scales = np.maximum(pilot_arr.reshape(-1, oracle.D).std(axis=0), 1e-4).astype(np.float32)

    ii, jj = np.triu_indices(n_anchors, k=1)
    return AnchorBank(
        oracle_name=oracle_name,
        histories=histories,
        conditions=conditions,
        true_states=true_states,
        posteriors=posteriors,
        scales=scales,
        pair_i=ii.astype(np.int64),
        pair_j=jj.astype(np.int64),
    )


def sample_anchor_mc_futures(
    oracle: Any,
    bank: AnchorBank,
    n_mc: int,
    pool_name: str,
    rep_index: int = 0,
    base_seed: int = 42,
    standardize: bool = True,
) -> np.ndarray:
    """Sample strictly independent [A, M, T*D] flattened future trajectory clouds for a given MC pool & repetition."""
    if pool_name not in MC_POOL_SEED_OFFSETS:
        raise ValueError(f"Unknown MC pool '{pool_name}'. Must be one of {list(MC_POOL_SEED_OFFSETS.keys())}")
    n_anchors = bank.histories.shape[0]
    offset = MC_POOL_SEED_OFFSETS[pool_name] + int(rep_index) * 10_000 + int(base_seed) * 131 + int(n_mc) * 7
    clouds = np.empty((n_anchors, int(n_mc), oracle.T * oracle.D), dtype=np.float32)
    inv_scales = (1.0 / bank.scales)[None, None, :]
    for a in range(n_anchors):
        if isinstance(oracle, HistoryStateOracle):
            y = v2_sample_future_conditional(
                oracle,
                bank.histories[a],
                bank.conditions[a],
                n_mc=int(n_mc),
                seed=offset + a * 37,
                posterior=bank.posteriors[a],
            )
        else:
            y = oracle.sample_future_conditional(
                bank.histories[a],
                bank.conditions[a],
                n_mc=int(n_mc),
                seed=offset + a * 37,
                posterior=bank.posteriors[a],
            )  # [M, T, D]
        if standardize:
            y = y * inv_scales
        clouds[a] = y.reshape(int(n_mc), oracle.T * oracle.D)
    return clouds
