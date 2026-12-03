"""Phase 3 runner: Ranking confidence audit, M1-M5 screening + weighting sensitivity, 10-seed confirmatory & extended."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_1.training.confirmatory_trainer import load_group_pair_tables
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pairs
from fdgnet.v2_2.metrics.ranking_confidence import analyze_ranking_confidence_stability
from fdgnet.v2_2.metrics.seed_level_inference import (
    format_p_value,
    hierarchical_bootstrap_ci,
    holm_correction,
    paired_seed_comparison_group_metric,
    paired_seed_comparison_pooled_spearman,
)
from fdgnet.v2_2.oracle.finite_sample_oracle import (
    build_fixed_anchor_bank,
    build_v22_oracle,
    sample_anchor_mc_futures,
)
from fdgnet.v2_2.training.v22_trainer import build_v22_uncertainty_bundle, run_v22_model


def _run_ranking_confidence_audit(r_values: List[int], seed: int = 42) -> pd.DataFrame:
    """Audit empirical ranking confidence q_hat_{ijk} across R in {10, 20, 30, 50} at M=64."""
    rows: List[Dict[str, Any]] = []
    r_max = max(r_values)
    for o_name in ("gaussian_temporal", "gaussian_coupling", "student_t", "garch_clustering"):
        oracle = build_v22_oracle(o_name, dependency_mode="joint")
        bank = build_fixed_anchor_bank(o_name, n_per_state=6, seed=seed, dependency_mode="joint")  # 18 anchors
        n_a = bank.histories.shape[0]
        pi, pj = bank.pair_i, bank.pair_j

        # Independent high-precision M=512 reference (MC-C)
        c_ref = sample_anchor_mc_futures(oracle, bank, n_mc=512, pool_name="MC-C", rep_index=0, base_seed=seed)
        ref_vals = exact_w1_pairs(c_ref, pi, pj, max_workers=12)
        ref_mat = np.zeros((n_a, n_a), dtype=np.float64)
        ref_mat[pi, pj] = ref_vals
        ref_mat[pj, pi] = ref_vals

        # R_max independent M=64 draws (MC-D)
        reps = np.zeros((r_max, n_a, n_a), dtype=np.float64)
        for r in range(r_max):
            cr = sample_anchor_mc_futures(oracle, bank, n_mc=64, pool_name="MC-D", rep_index=r, base_seed=seed)
            dv = exact_w1_pairs(cr, pi, pj, max_workers=12)
            reps[r, pi, pj] = dv
            reps[r, pj, pi] = dv

        audit_rows = analyze_ranking_confidence_stability(reps, ref_mat, r_values=r_values, n_triplets=2500, seed=seed)
        for ar in audit_rows:
            rows.append({"oracle": o_name, "mc_size": 64, **ar})
    return pd.DataFrame(rows)


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2/uncertainty_ranking.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2/phase_3"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_dir = PROJECT_ROOT / "outputs/v2_2/phase_3"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ds_cfg = cfg["dataset"]
    conf_seeds = [int(s) for s in cfg["confirmatory_seeds"]]
    ext_seeds = [int(s) for s in cfg["extended_seeds"]]
    scr_seeds = [int(s) for s in cfg["screening_seeds"]]

    # 1. Ranking confidence audit across R in {10, 20, 30, 50}
    print("[Phase 3] Step 1: Ranking confidence calibration audit (R=10..50)...", flush=True)
    df_rc = _run_ranking_confidence_audit(cfg["ranking_mc_repetitions_audit"], seed=42)
    df_rc.to_csv(rep_dir / "ranking_confidence.csv", index=False)

    ablation_rows: List[Dict[str, Any]] = []
    seed_rows: List[Dict[str, Any]] = []
    paired_rows: List[Dict[str, Any]] = []
    weight_sens_rows: List[Dict[str, Any]] = []
    m5_val_choice: Dict[str, float] = {}

    all_tasks = [
        (o, conf_seeds, "confirmatory_10seed") for o in cfg["confirmatory_oracles"]
    ] + [
        (o, ext_seeds, "exploratory_5seed") for o in cfg["extended_oracles"]
    ]

    for o_name, seeds, tier in all_tasks:
        print(f"[Phase 3] Building/loading bundle for {o_name} ({tier}, {len(seeds)} seeds)...", flush=True)
        ub = build_v22_uncertainty_bundle(
            oracle_name=o_name,
            dependency_mode=cfg["dependency_mode"],
            **ds_cfg,
            seed=42,
        )

        # Validation-only selection of M5 lambda_dist (STRICTLY using Validation Pooled Within-C Spearman, NEVER Test!)
        best_ld, best_val_sp = 0.01, -999.0
        for ld in cfg["m5_lambda_dist_grid"]:
            v_scores = []
            for s in scr_seeds:
                rdir = out_dir / "runs" / o_name / f"M5_val_ld{ld}" / f"seed_{s}"
                res = run_v22_model(
                    ub, cfg, "M5_token_soft_dist", seed=s, run_dir=rdir, method_override={"lambda_dist": float(ld)}, resume=True
                )
                v_scores.append(float(res["validation"]["pooled_within_c_spearman"]))
            m_v = float(np.nanmean(v_scores))
            if m_v > best_val_sp:
                best_val_sp = m_v
                best_ld = float(ld)
        m5_val_choice[o_name] = best_ld
        print(f"  [{o_name}] M5 validation-selected lambda_dist = {best_ld} (Val rho={best_val_sp:.4f})", flush=True)

        # Confidence weighting function sensitivity on 3 screening seeds
        if tier == "confirmatory_10seed":
            for wmode in cfg["weight_modes_screen"]:
                sp_list = []
                for s in scr_seeds:
                    rdir = out_dir / "runs" / o_name / f"M4_wmode_{wmode}" / f"seed_{s}"
                    res = run_v22_model(
                        ub, cfg, "M4_token_wsoft_rank", seed=s, run_dir=rdir, method_override={"weight_mode": wmode}, resume=True
                    )
                    sp_list.append(float(res["test"]["pooled_within_c_spearman"]))
                weight_sens_rows.append(
                    {
                        "oracle": o_name,
                        "weight_mode": wmode,
                        "n_seeds": len(scr_seeds),
                        "test_pooled_within_c_mean": float(np.nanmean(sp_list)),
                        "test_pooled_within_c_std": float(np.nanstd(sp_list, ddof=1)),
                    }
                )

        # Run all 5 canonical methods (M1..M5) + fair-budget Ensemble-Mean Hard Ranking control (M2_ens)
        method_specs_run = [
            ("M1_v21_hard_full", None, False),
            ("M2_token_hard_rank", None, False),
            ("M2b_hard_ens_mean", {"ranking_mode": "hard", "lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.0}, True),
            ("M3_token_soft_rank", None, False),
            ("M4_token_wsoft_rank", None, False),
            ("M5_token_soft_dist", {"lambda_dist": best_ld}, False),
        ]

        tables_by_m: Dict[str, List[dict]] = {}
        metrics_by_m: Dict[str, List[dict]] = {}

        for mname, m_ov, use_ens in method_specs_run:
            t_list, m_list = [], []
            for s in seeds:
                rdir = out_dir / "runs" / o_name / mname / f"seed_{s}"
                res = run_v22_model(
                    ub,
                    cfg,
                    method_name=mname if mname != "M2b_hard_ens_mean" else "M2_token_hard_rank",
                    seed=s,
                    run_dir=rdir,
                    method_override=m_ov,
                    use_ensemble_mean_for_hard=use_ens,
                    resume=True,
                )
                m_list.append(res)
                t_list.append(load_group_pair_tables(rdir / "test_group_pairs.npz"))
                seed_rows.append(
                    {
                        "tier": tier,
                        "oracle": o_name,
                        "method": mname,
                        "seed": s,
                        "pooled_within_c_spearman": float(res["test"]["pooled_within_c_spearman"]),
                        "pooled_within_c_kendall": float(res["test"]["pooled_within_c_kendall"]),
                        "within_c_precision@3": float(res["test"]["within_c_precision@3"]),
                        "within_c_local_w1@3": float(res["test"]["within_c_local_w1@3"]),
                        "runtime_sec": float(res["runtime"]["total_sec"]),
                    }
                )
            tables_by_m[mname] = t_list
            metrics_by_m[mname] = m_list

            bci = hierarchical_bootstrap_ci(t_list, repetitions=2000, seed=42)
            ablation_rows.append(
                {
                    "tier": tier,
                    "oracle": o_name,
                    "method": mname,
                    "n_seeds": len(seeds),
                    "pooled_within_c_point": bci["point"],
                    "ci_low": bci["ci_low"],
                    "ci_high": bci["ci_high"],
                    "seed_mean": bci["seed_mean"],
                    "seed_std": bci["seed_std"],
                    "kendall_mean": float(np.nanmean([m["test"]["pooled_within_c_kendall"] for m in m_list])),
                    "p3_mean": float(np.nanmean([m["test"]["within_c_precision@3"] for m in m_list])),
                    "local_w1_3_mean": float(np.nanmean([m["test"]["within_c_local_w1@3"] for m in m_list])),
                    "oracle_local_w1_3": float(np.nanmean([m["test"]["oracle_within_c_local_w1@3"] for m in m_list])),
                    "mean_runtime_sec": float(np.nanmean([m["runtime"]["total_sec"] for m in m_list])),
                }
            )
            print(
                f"  [{o_name} | {mname}] Pooled Within-C rho = {bci['point']:.4f} [{bci['ci_low']:.3f}, {bci['ci_high']:.3f}] | "
                f"P@3={ablation_rows[-1]['p3_mean']:.3f} | LW1@3={ablation_rows[-1]['local_w1_3_mean']:.4f}",
                flush=True,
            )

        # Exact Seed-level paired tests vs Primary Baseline M2_token_hard_rank (and M4 vs M2b_hard_ens_mean)
        for comp_name, ma, mb in [
            ("M3_soft_vs_M2_hard", "M3_token_soft_rank", "M2_token_hard_rank"),
            ("M4_wsoft_vs_M2_hard", "M4_token_wsoft_rank", "M2_token_hard_rank"),
            ("M4_wsoft_vs_M3_soft", "M4_token_wsoft_rank", "M3_token_soft_rank"),
            ("M4_wsoft_vs_M2b_ens_hard", "M4_token_wsoft_rank", "M2b_hard_ens_mean"),
            ("M5_soft_dist_vs_M2_hard", "M5_token_soft_dist", "M2_token_hard_rank"),
            ("M4_wsoft_vs_M1_v21_full", "M4_token_wsoft_rank", "M1_v21_hard_full"),
        ]:
            sp_c = paired_seed_comparison_pooled_spearman(tables_by_m[ma], tables_by_m[mb], bootstrap_reps=2000, seed=42)
            paired_rows.append(
                {
                    "tier": tier,
                    "oracle": o_name,
                    "comparison": comp_name,
                    "n_seeds": sp_c["n_seeds"],
                    "pooled_diff": sp_c["pooled_diff"],
                    "ci_low": sp_c["ci_low"],
                    "ci_high": sp_c["ci_high"],
                    "cohens_dz_seed": sp_c["cohens_dz_seed"],
                    "p_sign_flip": sp_c["p_sign_flip"],
                    "p_wilcoxon": sp_c["p_wilcoxon"],
                }
            )

    df_ab = pd.DataFrame(ablation_rows)
    df_sd = pd.DataFrame(seed_rows)
    df_pr = pd.DataFrame(paired_rows)
    df_ws = pd.DataFrame(weight_sens_rows)

    # Holm correction within tier
    df_pr["p_holm"] = np.nan
    for tier_k, idxs in df_pr.groupby("tier").groups.items():
        df_pr.loc[idxs, "p_holm"] = holm_correction(df_pr.loc[idxs, "p_sign_flip"].tolist())
    df_pr["p_sign_flip_fmt"] = df_pr["p_sign_flip"].map(format_p_value)
    df_pr["p_holm_fmt"] = df_pr["p_holm"].map(format_p_value)

    df_ab.to_csv(rep_dir / "ranking_ablation.csv", index=False)
    df_sd.to_csv(rep_dir / "seed_stability.csv", index=False)
    df_pr.to_csv(out_dir / "paired_ranking_tests.csv", index=False)
    df_ws.to_csv(out_dir / "weight_mode_sensitivity.csv", index=False)

    summary = {
        "total_sec": round(time.perf_counter() - t0, 2),
        "m5_val_selected_lambda_dist": m5_val_choice,
        "ablation": ablation_rows,
        "paired_tests": df_pr.to_dict(orient="records"),
        "weight_sensitivity": weight_sens_rows,
    }
    (out_dir / "phase_3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write uncertainty_ranking.md
    ab_lines = [
        f"| `{r['oracle']}` | {r['tier']} | `{r['method']}` | {r['pooled_within_c_point']:.4f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['kendall_mean']:.4f} | {r['p3_mean']:.3f} | {r['local_w1_3_mean']:.4f} (Ora {r['oracle_local_w1_3']:.4f}) |"
        for _, r in df_ab.iterrows()
    ]
    pr_lines = [
        f"| `{r['oracle']}` | {r['tier']} | `{r['comparison']}` | {r['pooled_diff']:+.4f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['cohens_dz_seed']:+.2f} | {r['p_sign_flip_fmt']} | {r['p_holm_fmt']} |"
        for _, r in df_pr.iterrows()
    ]
    ws_lines = [
        f"| `{r['oracle']}` | `{r['weight_mode']}` | {r['test_pooled_within_c_mean']:.4f} ± {r['test_pooled_within_c_std']:.4f} |"
        for _, r in df_ws.iterrows()
    ]

    md = f"""# Phase 3 — Uncertainty-Aware Ranking (M1–M5) & 10-Seed Confirmatory Evaluation

## 1. Gate 1 Adherence & Experimental Scope
- **Confirmatory 10-Seed Mechanisms (`42..902`)**: `gaussian_temporal` and `gaussian_coupling` (passed Gate 1 with $M_{{90}}=64$).
- **Extended 5-Seed Mechanisms (`42..402`, explicitly exploratory)**: `student_t` (noisy Exact $W_1$ stress test) and `garch_clustering` (Stationary-Marginal V2.2 Oracle).
- **Gate 1 Exclusion**: `moment_matched_bimodal` is intentionally **NOT** trained under L2-$W_1$ ranking here because Phase 1 proved its L2-$W_1$ reference does not converge even at $M=4096$ ($\\rho=0.43$, SNR $=0.33$ at $M=256$). Training ranking models on non-converged labels violates Gate 1.
- **M5 Validation-Only Hyperparameter Selection**: Selected $\\lambda_d$ strictly on Validation: `{m5_val_choice}`.
- **Fairness Control (`M2b_hard_ens_mean`)**: Included alongside single-draw `M2_token_hard_rank` to separate multi-replicate variance reduction from soft/confidence-weighted probabilistic loss shaping.

## 2. Five-Method Comparison (M1–M5 + M2b Control, Unified Pooled Within-C Estimator)

| Oracle | Tier | Method | Pooled Within-C ρ [95% Hier. CI] | Kendall τ | Within-C P@3 | Within-C Local $W_1@3$ |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(ab_lines)}

## 3. Exact Seed-Level Paired Statistical Comparisons

| Oracle | Tier | Comparison | Pooled Diff [95% Hier. CI] | Seed Cohen's $d_z$ | Exact Sign-Flip p | Holm-Adj p |
|---|---|---|---:|---:|---|---|
{chr(10).join(pr_lines)}

## 4. Confidence Weighting Function Sensitivity (3 Screening Seeds)

| Oracle | Weighting Mode | Test Pooled Within-C ρ (Mean ± SD) |
|---|---|---:|
{chr(10).join(ws_lines)}
"""
    (rep_dir / "uncertainty_ranking.md").write_text(md.strip() + "\n", encoding="utf-8")
    print(f"[Phase 3] Complete in {time.perf_counter()-t0:.1f}s! Reports written to {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
