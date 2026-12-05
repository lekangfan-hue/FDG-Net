"""UCOGL Oracle Builder & Strict Final-Budget Convergence Verification (E1).

Fixes two critical V2.2.1 audit findings:
  1. Final-Budget Convergence Gate: convergence is judged strictly at the FINAL adopted M_ref level
     (never latched by an intermediate M_ref level such as student_t_var at M=2048).
  2. Strict Task-Mode Separation:
     - task_mode == 'history_only'   -> Oracle dependency_mode='history_only' so P(Y|X, C) == P(Y|X) (zero hidden C!).
     - task_mode == 'condition_aware'-> Oracle dependency_mode='joint' so P(Y|X, C) depends on observable continuous C_i.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from fdgnet.ucogl.distances import (
    METRIC_PROVENANCE,
    TrajectoryMapConfig,
    compute_pairwise_distances,
)
from fdgnet.v2_2.metrics.distance_uncertainty import (
    safe_kendall,
    safe_spearman,
    top_k_overlap_and_jaccard,
)
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    build_v221_oracle,
    compute_exact_posterior,
    sample_posterior_mixture_futures,
)


VALID_TASK_MODES = ("history_only", "condition_aware")


def task_mode_to_dependency_mode(task_mode: str) -> str:
    """Map UCOGL task mode cleanly to Oracle dependency_mode (zero hidden condition mismatch)."""
    if task_mode == "history_only":
        return "history_only"
    if task_mode == "condition_aware":
        return "joint"
    raise ValueError(f"Unknown task_mode '{task_mode}'. Expected one of {VALID_TASK_MODES}")


def build_ucogl_oracle(
    mechanism: str,
    task_mode: str = "condition_aware",
    history_length: int = 48,
    prediction_length: int = 24,
) -> Any:
    """Instantiate Oracle generator strictly aligned with task_mode."""
    dep_mode = task_mode_to_dependency_mode(task_mode)
    return build_v221_oracle(
        mechanism=mechanism,
        dependency_mode=dep_mode,
        history_length=int(history_length),
        prediction_length=int(prediction_length),
    )


def generate_grouped_anchors(
    oracle: Any,
    n_groups: int,
    anchors_per_group: int,
    seed: int,
    task_mode: str,
) -> Dict[str, np.ndarray]:
    """Generate independent grouped anchors with zero trajectory overlap and exact Bayesian posteriors."""
    rng = np.random.default_rng(int(seed))
    nt = int(n_groups) * int(anchors_per_group)
    hs = np.zeros((nt, oracle.H, oracle.D), dtype=np.float32)
    cs = np.zeros((nt, oracle.q), dtype=np.float32)
    us = np.full((nt, 1), 0.5, dtype=np.float32)
    gids = np.zeros(nt, dtype=np.int64)
    sts = np.zeros(nt, dtype=np.int64)
    futs = np.zeros((nt, oracle.T, oracle.D), dtype=np.float32)

    idx = 0
    for g in range(int(n_groups)):
        # In history_only mode, condition vector is identically 0 so P(Y|X, C) == P(Y|X) everywhere
        cg = (
            np.zeros((oracle.q,), dtype=np.float32)
            if task_mode == "history_only"
            else rng.normal(0.0, 1.0, size=(oracle.q,)).astype(np.float32)
        )
        st_order = [k % oracle.K for k in range(int(anchors_per_group))]
        rng.shuffle(st_order)
        for sk in st_order:
            hi = oracle.sample_history(sk, 1, rng)[0]
            hs[idx] = hi
            cs[idx] = cg
            gids[idx] = g
            sts[idx] = sk
            futs[idx] = oracle.sample_observed_future(hi, cg, sk, rng)
            idx += 1

    post = compute_exact_posterior(oracle, hs).astype(np.float32)
    return {
        "history_raw": hs,
        "condition_raw": cs,
        "time_position": us,
        "group_id": gids,
        "true_state": sts,
        "future_observed_raw": futs,
        "posterior": post,
    }


@dataclass
class OracleValidationResult:
    """Result of strict final-budget Oracle validation for one (mechanism, task_mode, metric)."""

    mechanism: str
    task_mode: str
    metric: str
    metric_provenance: str
    status: str  # "CONVERGED" | "REFERENCE_UNRESOLVED"
    final_m_ref: int
    final_self_spearman: float
    final_self_kendall: float
    final_self_rel_err: float
    final_topk_overlap: float
    reference_matrix: np.ndarray        # [N, N] dual-stream average at final M_ref
    convergence_rows: List[Dict[str, Any]]


def _sample_mc_clouds_raw(
    oracle: Any,
    histories: np.ndarray,
    conditions: np.ndarray,
    posteriors: np.ndarray,
    n_mc: int,
    stream_offset: int,
) -> np.ndarray:
    n_a = int(histories.shape[0])
    out = np.empty((n_a, int(n_mc), oracle.T, oracle.D), dtype=np.float32)
    for a in range(n_a):
        out[a] = sample_posterior_mixture_futures(
            oracle, histories[a], conditions[a], n_mc=int(n_mc), seed=int(stream_offset) + a * 53, posterior=posteriors[a]
        )
    return out


def validate_oracle_reference(
    oracle: Any,
    mechanism: str,
    task_mode: str,
    histories: np.ndarray,
    conditions: np.ndarray,
    posteriors: np.ndarray,
    scales: np.ndarray,
    metric: str = "trajectory_energy",
    m_ref_levels: Sequence[int] = (512, 1024, 2048, 4096),
    traj_cfg: TrajectoryMapConfig = TrajectoryMapConfig(),
    convergence_spearman_min: float = 0.95,
    convergence_rel_err_max: float = 0.05,
    top_k: int = 5,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> OracleValidationResult:
    """Validate Oracle reference convergence STRICTLY at the FINAL adopted M_ref level (zero latch bug)."""
    n_a = int(histories.shape[0])
    pi, pj = np.triu_indices(n_a, k=1)
    levels = sorted(int(m) for m in m_ref_levels)

    conv_rows: List[Dict[str, Any]] = []
    prev_mean: Optional[np.ndarray] = None
    final_mean: Optional[np.ndarray] = None
    final_ok = False
    final_rho = float("nan")
    final_tau = float("nan")
    final_rel = float("nan")
    final_ov = float("nan")

    for lvl_idx, m_ref in enumerate(levels):
        # Strictly independent dual MC streams A and B at every level
        off_a = 30_000_000 + int(seed) * 1009 + lvl_idx * 700_000
        off_b = 40_000_000 + int(seed) * 1009 + lvl_idx * 700_000
        ca = _sample_mc_clouds_raw(oracle, histories, conditions, posteriors, n_mc=m_ref, stream_offset=off_a)
        cb = _sample_mc_clouds_raw(oracle, histories, conditions, posteriors, n_mc=m_ref, stream_offset=off_b)

        va = compute_pairwise_distances(ca, scales, pi, pj, metric=metric, traj_cfg=traj_cfg, device=device, seed=seed)
        vb = compute_pairwise_distances(cb, scales, pi, pj, metric=metric, traj_cfg=traj_cfg, device=device, seed=seed)
        vmean = 0.5 * (va + vb)

        rho = safe_spearman(va, vb)
        tau = safe_kendall(va, vb)
        ov, jac = top_k_overlap_and_jaccard(va, vb, n_anchors=n_a, pair_i=pi, pair_j=pj, k=top_k)
        rel = float(np.mean(np.abs(va - vb)) / max(float(np.mean(np.abs(vmean))), 1e-8))
        rho_prev = safe_spearman(vmean, prev_mean) if prev_mean is not None else float("nan")
        rel_prev = (
            float(np.mean(np.abs(vmean - prev_mean)) / max(float(np.mean(np.abs(vmean))), 1e-8))
            if prev_mean is not None
            else float("nan")
        )

        lvl_ok = bool(
            np.isfinite(rho)
            and rho >= float(convergence_spearman_min)
            and np.isfinite(rel)
            and rel <= float(convergence_rel_err_max)
        )
        conv_rows.append(
            {
                "mechanism": mechanism,
                "task_mode": task_mode,
                "metric": metric,
                "m_ref": m_ref,
                "self_spearman": rho,
                "self_kendall": tau,
                "self_topk_overlap": ov,
                "self_topk_jaccard": jac,
                "self_rel_err": rel,
                "spearman_vs_prev_m": rho_prev,
                "rel_err_vs_prev_m": rel_prev,
                "level_converged": lvl_ok,
            }
        )
        prev_mean = vmean
        final_mean = vmean
        # Strictly evaluate convergence on the FINAL adopted level (overwrite, NEVER latch!)
        final_ok = lvl_ok
        final_rho, final_tau, final_rel, final_ov = rho, tau, rel, ov

    assert final_mean is not None
    mat = np.zeros((n_a, n_a), dtype=np.float64)
    mat[pi, pj] = final_mean
    mat[pj, pi] = final_mean

    return OracleValidationResult(
        mechanism=mechanism,
        task_mode=task_mode,
        metric=metric,
        metric_provenance=METRIC_PROVENANCE[metric],
        status="CONVERGED" if final_ok else "REFERENCE_UNRESOLVED",
        final_m_ref=levels[-1],
        final_self_spearman=final_rho,
        final_self_kendall=final_tau,
        final_self_rel_err=final_rel,
        final_topk_overlap=final_ov,
        reference_matrix=mat,
        convergence_rows=conv_rows,
    )
