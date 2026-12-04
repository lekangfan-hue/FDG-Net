"""Phase C runner: Stage 2 Pilot (3 Seeds + Val-only HP selection + Condition-Shortcut ablation) & Stage 3 10-Seed Confirmatory."""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2_1.evaluation.statistical_tests import (
    format_p,
    holm_adjust,
    seed_level_bootstrap_ci,
    seed_level_paired_test,
)
from fdgnet.v2_2_1.training.v221_trainer import build_v221_dataset_bundle, train_and_eval_v221


METHODS_5 = (
    "M1_global_hard",
    "M2_within_hard",
    "M3_cross_hard",
    "M4_hybrid",
    "M5_selective_within",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pilot", "confirmatory"), default="pilot")
    args = parser.parse_args()

    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2_1/ranking.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2_1/phase_c"
    rep_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = PROJECT_ROOT / "checkpoints/v2_2_1/phase_c"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ds_cfg = cfg["dataset"]
    primary_mode = cfg["primary_input_mode"]
    pilot_seeds = [int(s) for s in cfg["pilot_seeds"]]
    conf_seeds = [int(s) for s in cfg["confirmatory_seeds"]]

    hp_path = rep_dir / "selected_hyperparams.json"
    selected_hp: Dict[str, Dict[str, float]] = json.loads(hp_path.read_text(encoding="utf-8")) if hp_path.exists() else {}

    if args.stage == "pilot":
        print(f"[Phase C | PILOT] Running 3-seed Pilot + Val-Only HP Selection + Condition-Shortcut Ablation...", flush=True)
        pilot_rows: List[Dict[str, Any]] = []
        hp_rows: List[Dict[str, Any]] = []
        ablation_rows: List[Dict[str, Any]] = []

        for mech in cfg["mechanisms"]:
            ub = build_v221_dataset_bundle(mechanism=mech, dependency_mode=cfg["dependency_mode"], **ds_cfg, seed=42)

            # 1. Validation-only selection of M4 lambda_c
            best_lc, best_lc_val = 0.25, -999.0
            for lc in cfg["m4_lambda_cross_grid"]:
                v_sc = []
                for s in pilot_seeds:
                    rdir = ckpt_root / "val_grid" / mech / f"M4_lc{lc}" / f"seed_{s}"
                    res = train_and_eval_v221(ub, cfg, "M4_hybrid", seed=s, run_dir=rdir, input_mode=primary_mode, lambda_cross=float(lc), resume=True)
                    v_sc.append(float(res["validation"]["within_c_spearman"]))
                mv = float(np.nanmean(v_sc))
                hp_rows.append({"mechanism": mech, "method": "M4_hybrid", "param": "lambda_cross", "value": float(lc), "val_within_c_spearman": mv})
                if mv > best_lc_val:
                    best_lc_val, best_lc = mv, float(lc)

            # 2. Validation-only selection of M5 tau
            best_tau, best_tau_val = 0.80, -999.0
            for tau in cfg["m5_tau_grid"]:
                v_sc, kept_l, err_l = [], [], []
                for s in pilot_seeds:
                    rdir = ckpt_root / "val_grid" / mech / f"M5_tau{tau}" / f"seed_{s}"
                    res = train_and_eval_v221(ub, cfg, "M5_selective_within", seed=s, run_dir=rdir, input_mode=primary_mode, selective_tau=float(tau), resume=True)
                    v_sc.append(float(res["validation"]["within_c_spearman"]))
                    kept_l.append(float(res["selective_telemetry"]["kept_fraction"]))
                    err_l.append(float(res["selective_telemetry"]["train_within_c_order_err"]))
                mv = float(np.nanmean(v_sc))
                hp_rows.append(
                    {
                        "mechanism": mech,
                        "method": "M5_selective_within",
                        "param": "tau",
                        "value": float(tau),
                        "val_within_c_spearman": mv,
                        "kept_fraction": float(np.nanmean(kept_l)),
                        "train_order_err": float(np.nanmean(err_l)),
                    }
                )
                if mv > best_tau_val:
                    best_tau_val, best_tau = mv, float(tau)

            selected_hp[mech] = {"lambda_cross": best_lc, "selective_tau": best_tau}
            print(f"  [{mech}] Val-selected M4 lambda_cross={best_lc} (val={best_lc_val:.3f}), M5 tau={best_tau} (val={best_tau_val:.3f})", flush=True)

            # 3. Pilot 3-seed comparison of M1-M5 under Primary History-Only mode
            for meth in METHODS_5:
                for s in pilot_seeds:
                    rdir = ckpt_root / "runs" / mech / primary_mode / meth / f"seed_{s}"
                    res = train_and_eval_v221(
                        ub, cfg, meth, seed=s, run_dir=rdir, input_mode=primary_mode,
                        lambda_cross=best_lc, selective_tau=best_tau, resume=True,
                    )
                    pilot_rows.append(
                        {
                            "mechanism": mech,
                            "input_mode": primary_mode,
                            "method": meth,
                            "seed": s,
                            "within_c_spearman": res["test"]["within_c_spearman"],
                            "within_c_kendall": res["test"]["within_c_kendall"],
                            "within_c_pairwise_acc": res["test"]["within_c_pairwise_acc"],
                            "within_c_local_w1@3": res["test"].get("within_c_local_w1@3", float("nan")),
                            "within_c_precision@3": res["test"]["within_c_precision@3"],
                            "cross_c_spearman": res["test"]["cross_c_spearman"],
                            "kept_fraction": res["selective_telemetry"]["kept_fraction"],
                            "dropped_fraction": res["selective_telemetry"]["dropped_fraction"],
                            "train_within_c_order_err": res["selective_telemetry"]["train_within_c_order_err"],
                            "mean_grad_norm": res["selective_telemetry"]["mean_grad_norm"],
                            "runtime_sec": res["runtime"]["total_sec"],
                        }
                    )

            # 4. Condition-Shortcut Input Ablation: History Only vs History + Continuous C (for M1 & M2)
            for imode in cfg["ablation_input_modes"]:
                for meth in ("M1_global_hard", "M2_within_hard"):
                    for s in pilot_seeds:
                        rdir = ckpt_root / "runs" / mech / imode / meth / f"seed_{s}"
                        res = train_and_eval_v221(ub, cfg, meth, seed=s, run_dir=rdir, input_mode=imode, resume=True)
                        ablation_rows.append(
                            {
                                "mechanism": mech,
                                "input_mode": imode,
                                "method": meth,
                                "seed": s,
                                "within_c_spearman": res["test"]["within_c_spearman"],
                                "cross_c_spearman": res["test"]["cross_c_spearman"],
                                "global_spearman": res["test"]["global_spearman"],
                            }
                        )

            df_m = pd.DataFrame([r for r in pilot_rows if r["mechanism"] == mech])
            summary_str = ", ".join(
                f"{m[:2]}={df_m[df_m['method']==m]['within_c_spearman'].mean():.3f}" for m in METHODS_5
            )
            print(f"  [{mech} | Pilot 3-seed Within-C Spearman] {summary_str}", flush=True)

        hp_path.write_text(json.dumps(selected_hp, indent=2), encoding="utf-8")
        pd.DataFrame(pilot_rows).to_csv(rep_dir / "pilot_3seed_raw.csv", index=False)
        pd.DataFrame(hp_rows).to_csv(rep_dir / "val_hyperparam_search.csv", index=False)
        pd.DataFrame(ablation_rows).to_csv(rep_dir / "condition_shortcut_ablation.csv", index=False)
        print(f"[Phase C | PILOT] Complete in {time.perf_counter()-t0:.1f}s!", flush=True)
        return

    # --- STAGE 3: 10-SEED CONFIRMATORY EXPERIMENTS ---
    print(f"[Phase C | CONFIRMATORY] Running 10 Independent Paired Seeds across M1-M5...", flush=True)
    raw_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []

    for mech in cfg["confirmatory_mechanisms"]:
        ub = build_v221_dataset_bundle(mechanism=mech, dependency_mode=cfg["dependency_mode"], **ds_cfg, seed=42)
        lc = float(selected_hp.get(mech, {}).get("lambda_cross", 0.25))
        tau = float(selected_hp.get(mech, {}).get("selective_tau", 0.80))

        by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in METHODS_5}
        for meth in METHODS_5:
            for s in conf_seeds:
                rdir = ckpt_root / "runs" / mech / primary_mode / meth / f"seed_{s}"
                res = train_and_eval_v221(
                    ub, cfg, meth, seed=s, run_dir=rdir, input_mode=primary_mode,
                    lambda_cross=lc, selective_tau=tau, resume=True,
                )
                row = {
                    "mechanism": mech,
                    "input_mode": primary_mode,
                    "method": meth,
                    "seed": s,
                    "within_c_spearman": res["test"]["within_c_spearman"],
                    "within_c_kendall": res["test"]["within_c_kendall"],
                    "within_c_pairwise_acc": res["test"]["within_c_pairwise_acc"],
                    "within_c_local_w1@3": res["test"].get("within_c_local_w1@3", float("nan")),
                    "oracle_within_c_local_w1@3": res["test"].get("oracle_within_c_local_w1@3", float("nan")),
                    "within_c_precision@3": res["test"]["within_c_precision@3"],
                    "within_c_precision@5": res["test"]["within_c_precision@5"],
                    "cross_c_spearman": res["test"]["cross_c_spearman"],
                    "global_spearman": res["test"]["global_spearman"],
                    "kept_fraction": res["selective_telemetry"]["kept_fraction"],
                    "dropped_fraction": res["selective_telemetry"]["dropped_fraction"],
                    "train_within_c_order_err": res["selective_telemetry"]["train_within_c_order_err"],
                    "mean_grad_norm": res["selective_telemetry"]["mean_grad_norm"],
                    "runtime_sec": res["runtime"]["total_sec"],
                }
                raw_rows.append(row)
                by_method[meth].append(row)

            # Seed-level aggregate + bootstrap CI
            sp_vals = [r["within_c_spearman"] for r in by_method[meth]]
            bci = seed_level_bootstrap_ci(sp_vals, repetitions=4000, seed=42)
            agg_rows.append(
                {
                    "mechanism": mech,
                    "method": meth,
                    "n_seeds": len(conf_seeds),
                    "within_c_spearman_mean": bci["mean"],
                    "within_c_spearman_std": bci["std"],
                    "within_c_spearman_ci_low": bci["ci_low"],
                    "within_c_spearman_ci_high": bci["ci_high"],
                    "within_c_kendall_mean": float(np.nanmean([r["within_c_kendall"] for r in by_method[meth]])),
                    "within_c_pairwise_acc_mean": float(np.nanmean([r["within_c_pairwise_acc"] for r in by_method[meth]])),
                    "within_c_local_w1@3_mean": float(np.nanmean([r["within_c_local_w1@3"] for r in by_method[meth]])),
                    "oracle_within_c_local_w1@3": float(np.nanmean([r["oracle_within_c_local_w1@3"] for r in by_method[meth]])),
                    "within_c_precision@3_mean": float(np.nanmean([r["within_c_precision@3"] for r in by_method[meth]])),
                    "cross_c_spearman_mean": float(np.nanmean([r["cross_c_spearman"] for r in by_method[meth]])),
                    "kept_fraction_mean": float(np.nanmean([r["kept_fraction"] for r in by_method[meth]])),
                    "mean_runtime_sec": float(np.nanmean([r["runtime_sec"] for r in by_method[meth]])),
                }
            )
            print(
                f"  [{mech} | {meth}] Within-C rho = {bci['mean']:.4f} ± {bci['std']:.4f} [{bci['ci_low']:.3f}, {bci['ci_high']:.3f}] | "
                f"Kendall={agg_rows[-1]['within_c_kendall_mean']:.3f} | PwAcc={agg_rows[-1]['within_c_pairwise_acc_mean']:.3f} | "
                f"LW1@3={agg_rows[-1]['within_c_local_w1@3_mean']:.4f}",
                flush=True,
            )

        # Seed-level paired statistical tests (Primary comparisons: M2 vs M1, M4 vs M1, M5 vs M1, M5 vs M2, M2 vs M3)
        for cname, ma, mb in [
            ("M2_within_vs_M1_global", "M2_within_hard", "M1_global_hard"),
            ("M4_hybrid_vs_M1_global", "M4_hybrid", "M1_global_hard"),
            ("M5_selective_vs_M1_global", "M5_selective_within", "M1_global_hard"),
            ("M5_selective_vs_M2_within", "M5_selective_within", "M2_within_hard"),
            ("M2_within_vs_M3_cross", "M2_within_hard", "M3_cross_hard"),
        ]:
            for metric in ("within_c_spearman", "within_c_kendall", "within_c_pairwise_acc", "within_c_local_w1@3"):
                sa = [r[metric] for r in by_method[ma]]
                sb = [r[metric] for r in by_method[mb]]
                tres = seed_level_paired_test(sa, sb, bootstrap_reps=4000, seed=42)
                test_rows.append({"mechanism": mech, "comparison": cname, "metric": metric, **tres})

    df_raw = pd.DataFrame(raw_rows)
    df_agg = pd.DataFrame(agg_rows)
    df_tst = pd.DataFrame(test_rows)

    # Holm correction strictly within each Primary Metric family across mechanisms & comparisons
    df_tst["p_holm_sign_flip"] = np.nan
    for met, idxs in df_tst.groupby("metric").groups.items():
        df_tst.loc[idxs, "p_holm_sign_flip"] = holm_adjust(df_tst.loc[idxs, "p_sign_flip"].tolist())
    df_tst["p_holm_fmt"] = df_tst["p_holm_sign_flip"].map(format_p)

    df_raw.to_csv(rep_dir / "confirmatory_10seed_raw.csv", index=False)
    df_agg.to_csv(rep_dir / "confirmatory_10seed_summary.csv", index=False)
    df_tst.to_csv(rep_dir / "confirmatory_paired_tests.csv", index=False)

    # Markdown report
    a_lines = [
        f"| `{r['mechanism']}` | `{r['method']}` | {r['within_c_spearman_mean']:.4f} [{r['within_c_spearman_ci_low']:.3f}, {r['within_c_spearman_ci_high']:.3f}] | {r['within_c_kendall_mean']:.4f} | {r['within_c_pairwise_acc_mean']:.4f} | {r['within_c_local_w1@3_mean']:.4f} | {r['within_c_precision@3_mean']:.3f} | {r['cross_c_spearman_mean']:.3f} | {r['kept_fraction_mean']:.2f} |"
        for _, r in df_agg.iterrows()
    ]
    t_sp = df_tst[df_tst["metric"] == "within_c_spearman"]
    t_lines = [
        f"| `{r['mechanism']}` | `{r['comparison']}` | {r['mean_diff']:+.4f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['cohens_dz_seed']:+.2f} | {r['p_sign_flip_fmt']} | {r['p_holm_fmt']} | {r['p_ttest_fmt']} | {r['p_wilcoxon_fmt']} |"
        for _, r in t_sp.iterrows()
    ]
    md = f"""# Phase C — Condition-Aware FDAR (M1–M5) 10-Seed Confirmatory Report

## 1. Strict Experimental Controls
- **Primary Model Input**: `history_only` ($Z_i = f_\\theta(X_i)$, discrete Condition ID strictly withheld from encoder; see `condition_shortcut_ablation.csv` for `history_plus_continuous_c` ablation).
- **Same Backbone & Budget**: All M1–M5 share identical DGCE architecture, `ConditionGroupBatchSampler`, optimizer, epochs, 10 paired seeds (`42..902`), and identical MC budget (`M=64, R=10`, `debiased_sinkhorn`).
- **Validation-Only Hyperparameters**: `{selected_hp}`.

## 2. Pre-Registered Primary & Secondary Metrics (10 Independent Paired Seeds)

| Mechanism | Method | Within-C ρ [Seed Boot CI] | Within-C τ | Pairwise Acc | Local $W_1@3$ (↓) | P@3 | Cross-C ρ | Kept Frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(a_lines)}

## 3. Strictly Seed-Level Paired Statistical Tests (Within-C Spearman, $2^{{10}}=1024$ Exact Sign-Flip)

| Mechanism | Comparison | Seed Mean Diff [Seed Boot CI] | Seed $d_z$ | Exact Sign-Flip p | Holm-Adj p | Paired t p | Wilcoxon p |
|---|---|---:|---:|---|---|---|---|
{chr(10).join(t_lines)}
"""
    (rep_dir / "ranking_comparison_report.md").write_text(md.strip() + "\n", encoding="utf-8")
    print(f"[Phase C | CONFIRMATORY] Complete in {time.perf_counter()-t0:.1f}s! Reports saved in {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
