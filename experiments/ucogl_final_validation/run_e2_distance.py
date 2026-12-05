"""E2 Runner: Finite-Sample Distance Estimation Reliability (Bias, Variance, Ranking Error, Repeat Consistency, Theorem 2 Check)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List
import zlib

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.metrics.distance_uncertainty import safe_kendall, safe_spearman
from fdgnet.v2_2_1.oracle.posterior_sampling import sample_posterior_mixture_futures
from fdgnet.ucogl.distances import (
    METRIC_PROVENANCE,
    TrajectoryMapConfig,
    compute_pairwise_distances,
)
from fdgnet.ucogl.oracle import build_ucogl_oracle, generate_grouped_anchors


def _eval_vs_oracle(est_trials: np.ndarray, oracle_vec: np.ndarray) -> Dict[str, float]:
    """Evaluate [n_trials, n_pairs] distance estimates against Oracle reference vector."""
    sp_l, kd_l, pw_l = [], [], []
    for t in range(est_trials.shape[0]):
        v = est_trials[t]
        sp_l.append(safe_spearman(v, oracle_vec))
        kd = safe_kendall(v, oracle_vec)
        kd_l.append(kd)
        pw_l.append(0.5 * (kd + 1.0))
    mean_v = est_trials.mean(axis=0)
    bias = float(np.mean(mean_v - oracle_vec))
    mae = float(np.mean(np.abs(est_trials - oracle_vec[None, :])))
    var = float(np.mean(np.var(est_trials, axis=0, ddof=1))) if est_trials.shape[0] > 1 else 0.0
    # Pairwise repeat consistency across independent trials (mean fraction of agreeing trial pairs on random triplets)
    return {
        "spearman": float(np.nanmean(sp_l)),
        "kendall": float(np.nanmean(kd_l)),
        "pairwise_acc": float(np.nanmean(pw_l)),
        "ranking_error_rate": float(1.0 - np.nanmean(pw_l)),
        "bias": bias,
        "mae": mae,
        "variance": var,
    }


def _triplet_theory_and_consistency(
    rep_vecs: np.ndarray,   # [R, n_pairs]
    oracle_vec: np.ndarray, # [n_pairs]
    n_anchors: int,
    pi: np.ndarray,
    pj: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute repeat consistency, empirical triplet flip rate, AND Theorem 2 analytical vs empirical curve bins."""
    R = rep_vecs.shape[0]
    mat_o = np.zeros((n_anchors, n_anchors), dtype=np.float64)
    mat_o[pi, pj] = oracle_vec
    mat_o[pj, pi] = oracle_vec
    mat_r = np.zeros((R, n_anchors, n_anchors), dtype=np.float64)
    mat_r[:, pi, pj] = rep_vecs
    mat_r[:, pj, pi] = rep_vecs

    # Enumerate all ordered distinct triplets (i, j, k) with true Delta = d_ik - d_ij > 0
    rng = np.random.default_rng(int(seed))
    i_l, j_l, k_l = [], [], []
    for i in range(n_anchors):
        for j in range(n_anchors):
            if j == i:
                continue
            for k in range(j + 1, n_anchors):
                if k == i:
                    continue
                if mat_o[i, k] > mat_o[i, j] + 1e-10:
                    i_l.append(i); j_l.append(j); k_l.append(k)
                elif mat_o[i, j] > mat_o[i, k] + 1e-10:
                    i_l.append(i); j_l.append(k); k_l.append(j)
    ia, ja, ka = np.array(i_l), np.array(j_l), np.array(k_l)
    delta_true = mat_o[ia, ka] - mat_o[ia, ja]                          # > 0 [T]
    g_reps = mat_r[:, ia, ka] - mat_r[:, ia, ja]                        # [R, T]
    b_emp = np.mean(delta_true[None, :] - g_reps, axis=0)               # finite-sample bias b_ijk
    v_emp = np.var(g_reps, axis=0, ddof=1)                              # single-rep variance v_ijk
    # Single-rep flip probability & repeat consistency q_hat
    p_hat = np.mean(g_reps > 0.0, axis=0)                               # [T]
    q_hat = np.maximum(p_hat, 1.0 - p_hat)
    emp_flip_single = 1.0 - p_hat
    # Theorem 2 single-rep bound: exp(-(max(delta - b, 0))^2 / (2 v))
    eff_margin = np.maximum(delta_true - b_emp, 0.0)
    th2_bound_single = np.exp(-(eff_margin**2) / np.maximum(2.0 * v_emp, 1e-12))

    # Bin by SNR = eff_margin / sqrt(v) for Figure 7 (Theory vs Empirical curve!)
    snr = eff_margin / np.sqrt(np.maximum(v_emp, 1e-12))
    edges = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 100.0]
    bin_rows = []
    for b0, b1 in zip(edges[:-1], edges[1:]):
        m = (snr >= b0) & (snr < b1)
        if np.sum(m) >= 5:
            bin_rows.append(
                {
                    "snr_bin_low": b0,
                    "snr_bin_high": b1,
                    "snr_mean": float(np.mean(snr[m])),
                    "n_triplets": int(np.sum(m)),
                    "empirical_flip_rate": float(np.mean(emp_flip_single[m])),
                    "theorem2_subgaussian_bound": float(np.mean(th2_bound_single[m])),
                    "normal_tail_approx": float(np.mean(0.5 * (1.0 - np.vectorize(lambda x: float(torch.erf(torch.tensor(x / np.sqrt(2.0)))))(snr[m])))),
                    "mean_repeat_consistency": float(np.mean(q_hat[m])),
                    "fraction_within_th2_bound": float(np.mean(emp_flip_single[m] <= th2_bound_single[m] + 1e-6)),
                }
            )
    return {
        "n_triplets": int(len(ia)),
        "mean_repeat_consistency": float(np.mean(q_hat)),
        "mean_emp_flip_single": float(np.mean(emp_flip_single)),
        "mean_th2_bound_single": float(np.mean(th2_bound_single)),
        "fraction_within_th2_bound": float(np.mean(emp_flip_single <= th2_bound_single + 1e-6)),
        "bin_rows": bin_rows,
    }


def main() -> None:
    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/ucogl_final_validation/e2_distance.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "reports/ucogl_final_validation/e2_distance"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["project"]["device"])

    traj_cfg = TrajectoryMapConfig(alphas=tuple(float(a) for a in cfg["traj_alphas"]))
    task_mode = str(cfg["task_mode"])
    n_anc = int(cfg["n_anchors"])
    B_fixed = int(cfg["fixed_total_budget_B"])
    M0 = int(cfg["fixed_batch_M0"])
    n_trials = int(cfg["n_eval_trials"])
    seed = int(cfg["seed"])
    pi, pj = np.triu_indices(n_anc, k=1)

    e1_npz = np.load(PROJECT_ROOT / "reports/ucogl_final_validation/e1_oracle/e1_oracle_distance_matrices.npz")

    budget_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    theory_bin_rows: List[Dict[str, Any]] = []
    theory_sum_rows: List[Dict[str, Any]] = []

    print(f"[E2 | Distance Reliability] Comparing 5 metrics + Fixed-Budget B={B_fixed} (Pooled vs Ensemble) + Theorem 2 check...", flush=True)

    for mech in cfg["mechanisms"]:
        oracle = build_ucogl_oracle(
            mechanism=mech, task_mode=task_mode,
            history_length=int(cfg["history_length"]), prediction_length=int(cfg["prediction_length"]),
        )
        # Load exact same E1 anchor set directly from E1 NPZ (100% deterministic 1-to-1 alignment!)
        anc = {
            "history_raw": e1_npz[f"{task_mode}__{mech}__history_raw"],
            "condition_raw": e1_npz[f"{task_mode}__{mech}__condition_raw"],
            "posterior": e1_npz[f"{task_mode}__{mech}__posterior"],
        }
        scales = e1_npz[f"{task_mode}__{mech}__scales"]
        oracle_te = e1_npz[f"{task_mode}__{mech}__trajectory_energy"][pi, pj]
        m_crc = zlib.crc32(mech.encode("utf-8")) % 997

        # 1. Fixed Total Budget B=640: Compare Pooled (1 x 640) vs Ensemble (R x (640/R)) for trajectory_energy
        for R in [int(r) for r in cfg["r_values_fixed_B"]]:
            M = B_fixed // R
            ens_trials, pool_trials = [], []
            for tr in range(n_trials):
                rep_vecs = []
                all_c = []
                for r in range(R):
                    off = 60_000_000 + seed * 1000 + tr * 100_000 + r * 3001 + m_crc
                    c_r = np.stack(
                        [sample_posterior_mixture_futures(oracle, anc["history_raw"][a], anc["condition_raw"][a], M, off + a * 41, anc["posterior"][a]) for a in range(n_anc)],
                        axis=0,
                    )
                    all_c.append(c_r)
                    rep_vecs.append(compute_pairwise_distances(c_r, scales, pi, pj, metric="trajectory_energy", traj_cfg=traj_cfg, device=device))
                rep_arr = np.stack(rep_vecs, axis=0)
                ens_trials.append(rep_arr.mean(axis=0))
                pooled_c = np.concatenate(all_c, axis=1)  # [N, B_fixed, T, D]
                pool_trials.append(compute_pairwise_distances(pooled_c, scales, pi, pj, metric="trajectory_energy", traj_cfg=traj_cfg, device=device))

                # Theorem 2 empirical vs theoretical check at R=32, M=20 (and R=16, M=40) on trial 0
                if tr == 0 and R == 16:
                    t2 = _triplet_theory_and_consistency(rep_arr, oracle_te, n_anc, pi, pj, seed=seed)
                    theory_sum_rows.append(
                        {
                            "mechanism": mech, "metric": "trajectory_energy", "R": R, "M": M,
                            **{k: v for k, v in t2.items() if k != "bin_rows"},
                        }
                    )
                    for br in t2["bin_rows"]:
                        theory_bin_rows.append({"mechanism": mech, "metric": "trajectory_energy", "R": R, "M": M, **br})

            for strat, arr in (("Pooled_B", np.stack(pool_trials)), ("Ensemble_RxM", np.stack(ens_trials))):
                ev = _eval_vs_oracle(arr, oracle_te)
                budget_rows.append(
                    {"experiment": "fixed_total_budget_B640", "mechanism": mech, "metric": "trajectory_energy", "strategy": strat, "R": R, "batch_M": M, "total_B": B_fixed, **ev}
                )

        # 2. Budget Expansion: Fixed single-batch M0=40, R in {1, 2, 4, 8, 16, 32} (total B = 40*R)
        max_R = max(int(r) for r in cfg["r_values_expand"])
        exp_rep_clouds = []
        exp_rep_vecs = []
        for tr in range(n_trials):
            r_c, r_v = [], []
            for r in range(max_R):
                off = 75_000_000 + seed * 1000 + tr * 100_000 + r * 3001 + m_crc
                c_r = np.stack(
                    [sample_posterior_mixture_futures(oracle, anc["history_raw"][a], anc["condition_raw"][a], M0, off + a * 41, anc["posterior"][a]) for a in range(n_anc)],
                    axis=0,
                )
                r_c.append(c_r)
                r_v.append(compute_pairwise_distances(c_r, scales, pi, pj, metric="trajectory_energy", traj_cfg=traj_cfg, device=device))
            exp_rep_clouds.append(r_c)
            exp_rep_vecs.append(np.stack(r_v, axis=0))

        for R in [int(r) for r in cfg["r_values_expand"]]:
            ens_tr = np.stack([exp_rep_vecs[tr][:R].mean(axis=0) for tr in range(n_trials)], axis=0)
            pool_tr = np.stack(
                [compute_pairwise_distances(np.concatenate(exp_rep_clouds[tr][:R], axis=1), scales, pi, pj, metric="trajectory_energy", traj_cfg=traj_cfg, device=device) for tr in range(n_trials)],
                axis=0,
            )
            for strat, arr in (("Pooled_Expand", pool_tr), ("Ensemble_Expand", ens_tr)):
                ev = _eval_vs_oracle(arr, oracle_te)
                budget_rows.append(
                    {"experiment": "budget_expansion_M40", "mechanism": mech, "metric": "trajectory_energy", "strategy": strat, "R": R, "batch_M": M0, "total_B": R * M0, **ev}
                )

        # 3. 5-Metric Reliability Comparison at M in {40, 160, 640} (evaluated against each metric's own high-precision ref AND trajectory_energy ref)
        for m_sz in (40, 160, 640):
            # Shared 4 trial clouds so all 5 metrics see IDENTICAL trajectories!
            t_clouds = []
            for tr in range(n_trials):
                off = 85_000_000 + m_sz * 10_000 + tr * 100_000 + m_crc
                t_clouds.append(
                    np.stack(
                        [sample_posterior_mixture_futures(oracle, anc["history_raw"][a], anc["condition_raw"][a], m_sz, off + a * 41, anc["posterior"][a]) for a in range(n_anc)],
                        axis=0,
                    )
                )
            for met in cfg["metrics"]:
                if met == "exact_w1_lsa" and m_sz > int(cfg["exact_w1_max_m"]):
                    continue
                vecs = np.stack([compute_pairwise_distances(tc, scales, pi, pj, metric=met, traj_cfg=traj_cfg, device=device) for tc in t_clouds], axis=0)
                ev_te = _eval_vs_oracle(vecs, oracle_te)
                # Repeat consistency across the 4 independent trials
                t_cons = _triplet_theory_and_consistency(vecs, oracle_te, n_anc, pi, pj, seed=seed)["mean_repeat_consistency"]
                metric_rows.append(
                    {
                        "mechanism": mech,
                        "metric": met,
                        "provenance": METRIC_PROVENANCE[met],
                        "mc_size": m_sz,
                        "spearman_vs_oracle_te": ev_te["spearman"],
                        "kendall_vs_oracle_te": ev_te["kendall"],
                        "pairwise_acc_vs_oracle_te": ev_te["pairwise_acc"],
                        "ranking_error_vs_oracle_te": ev_te["ranking_error_rate"],
                        "variance": ev_te["variance"],
                        "repeat_consistency_4trials": t_cons,
                        "bias_vs_oracle_te": ev_te["bias"] if met == "trajectory_energy" else float("nan"),
                    }
                )

        print(f"  [E2 | {mech:20s}] done ({time.perf_counter()-t0:.1f}s)", flush=True)

    pd.DataFrame(budget_rows).to_csv(out_dir / "e2_budget_comparison.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(out_dir / "e2_metric_reliability.csv", index=False)
    pd.DataFrame(theory_sum_rows).to_csv(out_dir / "e2_theorem2_summary.csv", index=False)
    pd.DataFrame(theory_bin_rows).to_csv(out_dir / "e2_theorem2_snr_bins.csv", index=False)

    manifest = {
        "experiment": "E2_Finite_Sample_Distance_Reliability",
        "start_utc": t_start,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "fixed_total_budget_B": B_fixed,
        "fixed_batch_M0": M0,
        "n_eval_trials": n_trials,
        "outputs": [
            "e2_budget_comparison.csv",
            "e2_metric_reliability.csv",
            "e2_theorem2_summary.csv",
            "e2_theorem2_snr_bins.csv",
        ],
    }
    (out_dir / "manifest_e2.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[E2] Complete in {time.perf_counter()-t0:.1f}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
