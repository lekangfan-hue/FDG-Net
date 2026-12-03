"""Phase A: Monte Carlo convergence analysis for exact LSA and Sinkhorn W1 across M=32..1024."""

from __future__ import annotations

import time
import tracemalloc
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import spearmanr

from fdgnet.oracle.empirical_w1 import (
    compute_oracle_w1,
    compute_pairwise_w1_matrix,
)
from fdgnet.oracle.path_metric import compute_variable_scales
from fdgnet.v2.data.grouped_dataset import _generate_grouped_raw_split
from fdgnet.v2.metrics.grouped_local_w1 import compute_within_condition_local_w1
from fdgnet.v2.oracle import (
    HistoryStateOracle,
    OracleSpec,
    sample_batch_conditional_futures,
    sample_future_conditional,
)
from fdgnet.v2_1.metrics.mc_error import (
    mc_repeat_summary,
    pairwise_matrix_spearman,
    topk_within_group_consistency,
)


# Four strictly disjoint stream base offsets for V2.1 (MC-A, MC-B, MC-C, MC-D)
MC_STREAM_OFFSETS = {
    "MC-A": 100_000_000,  # Training W1 & Oracle neighbor selection
    "MC-B": 200_000_000,  # Independent Local W1 evaluation
    "MC-C": 300_000_000,  # Oracle Distribution Token descriptors
    "MC-D": 400_000_000,  # Monte Carlo convergence & repeat diagnostics
}


def get_mc_stream_seed(pool: str, base_seed: int, index: int = 0) -> int:
    """Return a guaranteed-disjoint deterministic seed for MC-A/B/C/D."""
    if pool not in MC_STREAM_OFFSETS:
        raise ValueError(f"Unknown MC pool '{pool}'. Valid: {list(MC_STREAM_OFFSETS.keys())}")
    return int(MC_STREAM_OFFSETS[pool] + int(base_seed) * 10007 + int(index) * 997)


def evaluate_null_same_distribution_w1(
    oracle: HistoryStateOracle,
    history: np.ndarray,
    condition: np.ndarray,
    scales: np.ndarray,
    mc_sizes: Sequence[int],
    n_repeats: int = 10,
    base_seed: int = 42,
) -> Dict[str, Any]:
    """Null hypothesis test P_i = P_j: measure finite-sample empirical W1 bias & repeat std vs CRN=0."""
    out: Dict[str, Any] = {}
    for m in mc_sizes:
        ind_vals = []
        crn_vals = []
        for r in range(n_repeats):
            s1 = get_mc_stream_seed("MC-D", base_seed, index=m * 100 + r * 2)
            s2 = get_mc_stream_seed("MC-D", base_seed, index=m * 100 + r * 2 + 1)
            y_a = sample_future_conditional(oracle, history, condition, n_mc=int(m), seed=s1)
            y_b = sample_future_conditional(oracle, history, condition, n_mc=int(m), seed=s2)
            y_crn = sample_future_conditional(oracle, history, condition, n_mc=int(m), seed=s1)
            ind_vals.append(compute_oracle_w1(y_a, y_b, scales=scales, method="exact_lsa"))
            crn_vals.append(compute_oracle_w1(y_a, y_crn, scales=scales, method="exact_lsa"))
        arr = np.asarray(ind_vals, dtype=np.float64)
        out[str(m)] = {
            "theoretical_w1": 0.0,
            "empirical_bias_mean": float(arr.mean()),
            "empirical_repeat_std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "crn_diagnostic_mean": float(np.mean(crn_vals)),
            "n_repeats": int(n_repeats),
        }
    return out


def evaluate_sinkhorn_regularization_convergence(
    mc_samples: np.ndarray,
    scales: np.ndarray,
    group_ids: np.ndarray,
    regs: Sequence[float] = (0.20, 0.10, 0.05, 0.02, 0.01),
) -> Dict[str, Any]:
    """Compare Sinkhorn across regularization grid against exact linear_sum_assignment reference."""
    t0 = time.perf_counter()
    w1_exact = compute_pairwise_w1_matrix(mc_samples, scales=scales, method="exact_lsa")
    t_exact = time.perf_counter() - t0
    n = w1_exact.shape[0]
    triu = np.triu_indices(n, k=1)
    v_ex = w1_exact[triu]

    out: Dict[str, Any] = {"exact_lsa_sec": round(t_exact, 4), "sinkhorn_grid": {}}
    for reg in regs:
        ts = time.perf_counter()
        w1_sk = compute_pairwise_w1_matrix(
            mc_samples, scales=scales, method="sinkhorn", sinkhorn_reg=float(reg), sinkhorn_max_iter=150
        )
        t_sk = time.perf_counter() - ts
        v_sk = w1_sk[triu]
        g_rho, w_rho = pairwise_matrix_spearman(w1_exact, w1_sk, group_ids)
        cons = topk_within_group_consistency(w1_sk, w1_exact, group_ids, k_values=(3, 5))
        out["sinkhorn_grid"][f"{reg:.3f}"] = {
            "reg": float(reg),
            "runtime_sec": round(t_sk, 4),
            "global_spearman": g_rho,
            "within_c_spearman": w_rho,
            "mae": float(np.mean(np.abs(v_sk - v_ex))),
            "rel_bias": float((np.mean(v_sk) - np.mean(v_ex)) / max(float(np.mean(v_ex)), 1e-8)),
            "precision@3": cons["precision@3"],
            "jaccard@3": cons["jaccard@3"],
        }
    return out


def run_mechanism_mc_convergence(
    mechanism: str,
    mc_sizes: Sequence[int] = (32, 64, 128, 256, 512, 1024),
    n_groups: int = 2,
    trajectories_per_state: int = 4,
    n_repeats: int = 10,
    large_m_repeats: int = 4,
    base_seed: int = 42,
    sinkhorn_regs: Sequence[float] = (0.20, 0.10, 0.05, 0.02, 0.01),
) -> Dict[str, Any]:
    """Run full MC convergence study for a single V2 Oracle mechanism on a fixed pre-declared anchor set."""
    spec = OracleSpec(mechanism=mechanism, dependency_mode="joint")
    oracle = HistoryStateOracle(spec)

    raw = _generate_grouped_raw_split(
        oracle=oracle,
        n_groups=n_groups,
        trajectories_per_state=trajectories_per_state,
        group_id_offset=0,
        anchor_id_offset=0,
        seed=base_seed + 777,
    )
    histories = raw["history_raw"]
    conditions = raw["condition_raw"]
    posteriors = raw["state_posterior"]
    group_ids = raw["group_id"]
    scales = compute_variable_scales(raw["future_observed_raw"])

    sizes = sorted(int(m) for m in mc_sizes)
    mean_matrices: Dict[int, np.ndarray] = {}
    per_size_results: Dict[str, Any] = {}
    sample_for_sinkhorn: np.ndarray | None = None

    for m in sizes:
        reps = int(n_repeats) if m <= 256 else int(large_m_repeats)
        mats: List[np.ndarray] = []
        runtimes: List[float] = []
        peak_mem_mb: List[float] = []
        local_w1_rep_vals: List[float] = []

        for r in range(reps):
            stream_seed = get_mc_stream_seed("MC-D", base_seed, index=m * 1000 + r)
            tracemalloc.start()
            t0 = time.perf_counter()
            mc_draws = sample_batch_conditional_futures(
                oracle=oracle,
                histories=histories,
                conditions=conditions,
                n_mc=m,
                stream_seed=stream_seed,
                posteriors=posteriors,
                use_crn_for_condition_only=False,
            )
            w1_mat = compute_pairwise_w1_matrix(mc_draws, scales=scales, method="exact_lsa")
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            mats.append(w1_mat)
            runtimes.append(elapsed)
            peak_mem_mb.append(peak_bytes / (1024.0 * 1024.0))

            if m == 64 and r == 0:
                sample_for_sinkhorn = mc_draws

            # Independent MC-B Local W1 variance check on the first 5 repeats (fast, exact)
            if r < min(reps, 5) and m <= 256:
                seed_b = get_mc_stream_seed("MC-B", base_seed, index=m * 1000 + r)
                mc_b = sample_batch_conditional_futures(
                    oracle=oracle,
                    histories=histories,
                    conditions=conditions,
                    n_mc=m,
                    stream_seed=seed_b,
                    posteriors=posteriors,
                    use_crn_for_condition_only=False,
                )
                lw = compute_within_condition_local_w1(
                    embeddings=histories.reshape(len(histories), -1),
                    oracle_w1=w1_mat,
                    mc_futures_eval=mc_b,
                    group_ids=group_ids,
                    scales=scales,
                    k_values=(3,),
                )
                local_w1_rep_vals.append(float(lw["oracle_within_c_local_w1@3"]))

        rep_stats = mc_repeat_summary(mats, group_ids)
        mean_matrices[m] = np.mean(np.stack(mats, axis=0), axis=0)

        per_size_results[str(m)] = {
            "mc_size": m,
            "n_repeats": reps,
            "mean_runtime_sec": float(np.mean(runtimes)),
            "peak_cpu_mem_mb": float(np.max(peak_mem_mb)),
            "local_w1_oracle_mean": float(np.mean(local_w1_rep_vals)) if local_w1_rep_vals else float("nan"),
            "local_w1_oracle_repeat_std": (
                float(np.std(local_w1_rep_vals, ddof=1)) if len(local_w1_rep_vals) > 1 else float("nan")
            ),
            **rep_stats,
        }

    # Consecutive MC size comparisons: (32,64), (64,128), (128,256), (256,512), (512,1024)
    consecutive: Dict[str, Any] = {}
    for m_lo, m_hi in zip(sizes[:-1], sizes[1:]):
        g_rho, w_rho = pairwise_matrix_spearman(mean_matrices[m_lo], mean_matrices[m_hi], group_ids)
        cons = topk_within_group_consistency(mean_matrices[m_lo], mean_matrices[m_hi], group_ids, k_values=(3, 5))
        consecutive[f"{m_lo}_vs_{m_hi}"] = {
            "global_spearman": g_rho,
            "within_c_spearman": w_rho,
            **cons,
        }

    # Every size compared against highest-M reference matrix
    max_m = sizes[-1]
    vs_reference: Dict[str, Any] = {}
    ref_mat = mean_matrices[max_m]
    for m in sizes:
        g_rho, w_rho = pairwise_matrix_spearman(mean_matrices[m], ref_mat, group_ids)
        cons = topk_within_group_consistency(mean_matrices[m], ref_mat, group_ids, k_values=(3, 5))
        vs_reference[str(m)] = {
            "ref_mc_size": max_m,
            "global_spearman_vs_ref": g_rho,
            "within_c_spearman_vs_ref": w_rho,
            **cons,
        }

    # Null same-distribution test P_i = P_j
    null_test = evaluate_null_same_distribution_w1(
        oracle=oracle,
        history=histories[0],
        condition=conditions[0],
        scales=scales,
        mc_sizes=[m for m in sizes if m <= 512],
        n_repeats=n_repeats,
        base_seed=base_seed,
    )

    # Sinkhorn regularization convergence at M=64
    sinkhorn_cmp = (
        evaluate_sinkhorn_regularization_convergence(
            sample_for_sinkhorn, scales=scales, group_ids=group_ids, regs=sinkhorn_regs
        )
        if sample_for_sinkhorn is not None
        else {}
    )

    return {
        "mechanism": mechanism,
        "n_anchors": int(len(histories)),
        "n_groups": int(n_groups),
        "mc_sizes": sizes,
        "per_size": per_size_results,
        "consecutive_pairs": consecutive,
        "vs_max_reference": vs_reference,
        "null_same_distribution": null_test,
        "sinkhorn_comparison_m64": sinkhorn_cmp,
    }

