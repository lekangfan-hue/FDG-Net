"""Phase B runner: Finite-sample multi-metric distance reliability + Fair-Budget MC Ensemble (Single vs Ensemble vs Pooled)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.metrics.distance_uncertainty import (
    pairwise_ordering_accuracy,
    safe_kendall,
    safe_spearman,
    top_k_overlap_and_jaccard,
)
from fdgnet.v2_2_1.oracle.distance_estimation import (
    debiased_sinkhorn_pairs,
    energy_distance_pairs,
    estimate_median_bandwidth,
    exact_w1_pairs,
    make_fixed_unit_projections,
    rbf_mmd_pairs,
    sliced_w1_pairs,
)
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    build_v221_oracle,
    sample_posterior_mixture_futures,
)


def _sample_bank_clouds(oracle, histories, conditions, posteriors, scales, n_mc: int, offset: int) -> np.ndarray:
    n_a = histories.shape[0]
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, :]
    clouds = np.empty((n_a, int(n_mc), oracle.T * oracle.D), dtype=np.float32)
    for a in range(n_a):
        y = sample_posterior_mixture_futures(
            oracle, histories[a], conditions[a], n_mc=int(n_mc), seed=int(offset) + a * 43, posterior=posteriors[a]
        )
        clouds[a] = (y * inv_s).reshape(int(n_mc), oracle.T * oracle.D)
    return clouds


def _eval_reps_vs_ref(
    reps: np.ndarray,
    ref_vec: np.ndarray,
    n_anchors: int,
    pi: np.ndarray,
    pj: np.ndarray,
    ref_converged: bool,
    top_k: int = 5,
    same_metric_scale: bool = True,
) -> Dict[str, float]:
    """Summarize [R, P] repeated distance vectors against Oracle Mixture W1 reference."""
    R, P = reps.shape
    pair_mean = reps.mean(axis=0)
    pair_var = reps.var(axis=0, ddof=1) if R > 1 else np.zeros(P)
    pair_std = np.sqrt(pair_var)

    # Inter-replicate variance / SNR (valid regardless of reference convergence)
    sig_std = float(np.std(pair_mean))
    noise_rms = float(np.sqrt(np.mean(pair_var)))
    snr = float(sig_std / max(noise_rms, 1e-12)) if noise_rms > 0 else float("nan")

    if not ref_converged:
        return {
            "spearman_vs_oracle_w1": float("nan"),
            "kendall_vs_oracle_w1": float("nan"),
            "pairwise_ranking_acc": float("nan"),
            "ranking_error_rate": float("nan"),
            "precision_at_k": float("nan"),
            "topk_jaccard": float("nan"),
            "mae_dist": float("nan"),
            "bias_dist": float("nan"),
            "var_dist": float(np.mean(pair_var)),
            "ci95_coverage": float("nan"),
            "distance_snr": snr,
        }

    sp_l, kd_l, poa_l, pk_l, jac_l = [], [], [], [], []
    for r in range(R):
        est = reps[r]
        sp_l.append(safe_spearman(est, ref_vec))
        kd_l.append(safe_kendall(est, ref_vec))
        poa_l.append(pairwise_ordering_accuracy(est, ref_vec))
        pk, jac = top_k_overlap_and_jaccard(est, ref_vec, n_anchors=n_anchors, pair_i=pi, pair_j=pj, k=top_k)
        pk_l.append(pk)
        jac_l.append(jac)

    if same_metric_scale:
        mae = float(np.mean(np.abs(reps - ref_vec[None, :])))
        bias = float(np.mean(pair_mean - ref_vec))
        ci_lo = np.quantile(reps, 0.025, axis=0)
        ci_hi = np.quantile(reps, 0.975, axis=0)
        cov = float(np.mean((ref_vec >= ci_lo) & (ref_vec <= ci_hi)))
    else:
        # Energy Distance / MMD / Sliced W1 have different numeric scales than W1: never equate numerically!
        mae, bias, cov = float("nan"), float("nan"), float("nan")

    poa_m = float(np.nanmean(poa_l))
    return {
        "spearman_vs_oracle_w1": float(np.nanmean(sp_l)),
        "kendall_vs_oracle_w1": float(np.nanmean(kd_l)),
        "pairwise_ranking_acc": poa_m,
        "ranking_error_rate": float(1.0 - poa_m) if np.isfinite(poa_m) else float("nan"),
        "precision_at_k": float(np.nanmean(pk_l)),
        "topk_jaccard": float(np.nanmean(jac_l)),
        "mae_dist": mae,
        "bias_dist": bias,
        "var_dist": float(np.mean(pair_var)),
        "ci95_coverage": cov,
        "distance_snr": snr,
    }


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2_1/distance.yaml").read_text(encoding="utf-8"))
    pa_dir = PROJECT_ROOT / "reports/v2_2_1/phase_a"
    pb_dir = PROJECT_ROOT / "reports/v2_2_1/phase_b"
    pb_dir.mkdir(parents=True, exist_ok=True)

    df_pa = pd.read_csv(pa_dir / "oracle_mixture_reference.csv").set_index("mechanism")
    pa_npz = np.load(pa_dir / "oracle_distance_matrix.npz", allow_pickle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["seed"])
    n_reps = int(cfg["n_repetitions"])
    reg = float(cfg["sinkhorn_reg"])
    projs = make_fixed_unit_projections(120, max_projections=int(cfg["sliced_w1_projections"]), seed=seed + 555)

    t0 = time.perf_counter()
    print(f"[Phase B] Multi-metric M-sweep & Fair-Budget MC Ensemble on {device}...", flush=True)

    stab_rows: List[Dict[str, Any]] = []
    var_rows: List[Dict[str, Any]] = []
    budget_rows: List[Dict[str, Any]] = []

    # --- PART 1: 7 Mechanisms x 5 Estimators x M in {64, 128, 256, 512, 1024} ---
    for m_idx, mech in enumerate(cfg["mechanisms"]):
        oracle = build_v221_oracle(mech, dependency_mode=cfg["dependency_mode"])
        histories = pa_npz[f"{mech}__histories"]
        conditions = pa_npz[f"{mech}__conditions"]
        posteriors = pa_npz[f"{mech}__posteriors"]
        scales = pa_npz[f"{mech}__scales"]
        ref_mat = pa_npz[f"{mech}__oracle_mixture_w1"]
        ref_ok = bool(df_pa.loc[mech, "status"] == "CONVERGED")

        n_a = int(histories.shape[0])
        pi, pj = np.triu_indices(n_a, k=1)
        ref_vec = ref_mat[pi, pj].astype(np.float64)

        pilot_c = _sample_bank_clouds(oracle, histories, conditions, posteriors, scales, 128, 30_000_000 + m_idx * 1000)
        bw_med = estimate_median_bandwidth(pilot_c, max_points=512, seed=seed)

        for m_val in cfg["mc_sample_sizes"]:
            m_int = int(m_val)
            do_ex = m_int <= int(cfg["exact_w1_max_m"])
            r_ex_lim = min(n_reps, 6) if m_int == 512 else n_reps
            ex_l, sk_l, sw_l, ed_l, mmd_l = [], [], [], [], []
            for r in range(n_reps):
                off = 40_000_000 + m_idx * 1_000_000 + m_int * 1000 + r * 70
                clouds = _sample_bank_clouds(oracle, histories, conditions, posteriors, scales, m_int, off)
                if do_ex and r < r_ex_lim:
                    ex_l.append(exact_w1_pairs(clouds, pi, pj, max_workers=12))
                sk_l.append(debiased_sinkhorn_pairs(clouds, pi, pj, reg=reg, n_iters=50, device=device))
                sw_l.append(sliced_w1_pairs(clouds, pi, pj, projs, device=device))
                ed_l.append(energy_distance_pairs(clouds, pi, pj, device=device))
                mmd_l.append(rbf_mmd_pairs(clouds, pi, pj, bandwidth=bw_med, device=device))

            bundles = [
                ("debiased_sinkhorn", sk_l, True),
                ("sliced_w1", sw_l, False),
                ("energy_distance", ed_l, False),
                ("rbf_mmd", mmd_l, False),
            ]
            if do_ex:
                bundles.insert(0, ("exact_w1_lsa", ex_l, True))

            for ename, rlist, same_sc in bundles:
                st = _eval_reps_vs_ref(
                    np.stack(rlist, axis=0), ref_vec, n_a, pi, pj, ref_converged=ref_ok, top_k=int(cfg["top_k"]), same_metric_scale=same_sc
                )
                stab_rows.append({"mechanism": mech, "ref_status": df_pa.loc[mech, "status"], "estimator": ename, "mc_size": m_int, **st})
                var_rows.append(
                    {
                        "mechanism": mech,
                        "estimator": ename,
                        "mc_size": m_int,
                        "bias_dist": st["bias_dist"],
                        "var_dist": st["var_dist"],
                        "std_dist": float(np.sqrt(max(st["var_dist"], 0.0))),
                        "distance_snr": st["distance_snr"],
                        "ranking_error_rate": st["ranking_error_rate"],
                    }
                )
        print(f"  [Part 1 | {mech}] done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # --- PART 2: Fair-Budget MC Ensemble (Single vs Ensemble vs Pooled at IDENTICAL total B=640) + Budget Expansion ---
    total_B = int(cfg["fair_budget_total_B"])
    n_trials = int(cfg["fair_budget_trials"])
    m0 = int(cfg["expansion_batch_M0"])

    for m_idx, mech in enumerate(cfg["fair_budget_mechanisms"]):
        oracle = build_v221_oracle(mech, dependency_mode=cfg["dependency_mode"])
        histories = pa_npz[f"{mech}__histories"]
        conditions = pa_npz[f"{mech}__conditions"]
        posteriors = pa_npz[f"{mech}__posteriors"]
        scales = pa_npz[f"{mech}__scales"]
        ref_mat = pa_npz[f"{mech}__oracle_mixture_w1"]
        n_a = int(histories.shape[0])
        pi, pj = np.triu_indices(n_a, k=1)
        ref_vec = ref_mat[pi, pj].astype(np.float64)

        # A. Single Estimate at total budget B (n_trials independent repeats)
        single_vecs = []
        for tr in range(n_trials):
            c_b = _sample_bank_clouds(oracle, histories, conditions, posteriors, scales, total_B, 70_000_000 + m_idx * 500_000 + tr * 1000)
            single_vecs.append(debiased_sinkhorn_pairs(c_b, pi, pj, reg=reg, n_iters=50, device=device))
        st_s = _eval_reps_vs_ref(np.stack(single_vecs), ref_vec, n_a, pi, pj, ref_converged=True, same_metric_scale=True)
        budget_rows.append(
            {
                "experiment": "fixed_total_budget",
                "mechanism": mech,
                "strategy": "A_Single_B",
                "R": 1,
                "batch_M": total_B,
                "total_budget_B": total_B,
                **st_s,
            }
        )

        # B. Ensemble (R batches of B/R averaged) & C. Pooled (same R batches pooled to size B)
        for r_val in cfg["fair_budget_R_values"]:
            r_int = int(r_val)
            m_sub = total_B // r_int
            ens_vecs, pool_vecs = [], []
            for tr in range(n_trials):
                batch_clouds = []
                batch_dists = []
                for b_i in range(r_int):
                    off = 80_000_000 + m_idx * 500_000 + r_int * 10_000 + tr * 500 + b_i * 7
                    cb = _sample_bank_clouds(oracle, histories, conditions, posteriors, scales, m_sub, off)
                    batch_clouds.append(cb)
                    batch_dists.append(debiased_sinkhorn_pairs(cb, pi, pj, reg=reg, n_iters=50, device=device))
                ens_vecs.append(np.mean(batch_dists, axis=0))
                pooled_c = np.concatenate(batch_clouds, axis=1)  # [A, B, TD]
                pool_vecs.append(debiased_sinkhorn_pairs(pooled_c, pi, pj, reg=reg, n_iters=50, device=device))

            st_e = _eval_reps_vs_ref(np.stack(ens_vecs), ref_vec, n_a, pi, pj, ref_converged=True, same_metric_scale=True)
            st_p = _eval_reps_vs_ref(np.stack(pool_vecs), ref_vec, n_a, pi, pj, ref_converged=True, same_metric_scale=True)
            budget_rows.append(
                {"experiment": "fixed_total_budget", "mechanism": mech, "strategy": "B_Ensemble_R_x_B_over_R", "R": r_int, "batch_M": m_sub, "total_budget_B": total_B, **st_e}
            )
            budget_rows.append(
                {"experiment": "fixed_total_budget", "mechanism": mech, "strategy": "C_Pooled_B", "R": r_int, "batch_M": m_sub, "total_budget_B": total_B, **st_p}
            )

        # Separately labeled Budget-Expansion Experiment (fixed batch M_0=64, total budget = R * 64)
        for r_val in cfg["expansion_R_values"]:
            r_int = int(r_val)
            exp_vecs = []
            for tr in range(min(n_trials, 6)):
                bd = []
                for b_i in range(r_int):
                    off = 90_000_000 + m_idx * 500_000 + r_int * 10_000 + tr * 500 + b_i * 7
                    cb = _sample_bank_clouds(oracle, histories, conditions, posteriors, scales, m0, off)
                    bd.append(debiased_sinkhorn_pairs(cb, pi, pj, reg=reg, n_iters=50, device=device))
                exp_vecs.append(np.mean(bd, axis=0))
            st_x = _eval_reps_vs_ref(np.stack(exp_vecs), ref_vec, n_a, pi, pj, ref_converged=True, same_metric_scale=True)
            budget_rows.append(
                {"experiment": "budget_expansion_fixed_M0", "mechanism": mech, "strategy": "D_Expand_R_x_64", "R": r_int, "batch_M": m0, "total_budget_B": r_int * m0, **st_x}
            )
        print(f"  [Part 2 | Fair Budget {mech}] done ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_stab = pd.DataFrame(stab_rows)
    df_var = pd.DataFrame(var_rows)
    df_bud = pd.DataFrame(budget_rows)
    df_stab.to_csv(pb_dir / "mc_ranking_stability.csv", index=False)
    df_var.to_csv(pb_dir / "mc_variance_analysis.csv", index=False)
    df_bud.to_csv(pb_dir / "mc_budget_comparison.csv", index=False)

    # Write concise Phase B markdown report
    b_fix = df_bud[df_bud["experiment"] == "fixed_total_budget"]
    b_lines = [
        f"| `{r['mechanism']}` | `{r['strategy']}` | {r['R']} | {r['batch_M']} | {r['total_budget_B']} | {r['spearman_vs_oracle_w1']:.4f} | {r['ranking_error_rate']:.4f} | {r['bias_dist']:+.4f} | {r['var_dist']:.2e} |"
        for _, r in b_fix[b_fix["R"].isin([1, 5, 10, 20, 40])].iterrows()
    ]
    md = f"""# Phase B — Finite-Sample Distance Reliability & Fair-Budget MC Ensemble Analysis

## 1. Fair-Budget Comparison (Identical Total Budget $B = {total_B}$ per Anchor: Single vs Ensemble vs Pooled)

| Mechanism | Strategy | $R$ | Batch $M$ | Total $B$ | Spearman vs Oracle $W_1$ | Ranking Error Rate (↓) | Bias | Variance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(b_lines)}

完整 7 类机制 × 5 类估计器（Exact $W_1$、Debiased Sinkhorn、Sliced $W_1$、Energy、RBF-MMD）及预算扩展实验（固定 $M_0=64$, $R=1..40$）见 `mc_ranking_stability.csv`、`mc_variance_analysis.csv` 与 `mc_budget_comparison.csv`。
"""
    (pb_dir / "distance_reliability_report.md").write_text(md.strip() + "\n", encoding="utf-8")
    print(f"[Phase B] Complete in {time.perf_counter()-t0:.1f}s! Saved in {pb_dir}", flush=True)


if __name__ == "__main__":
    main()
