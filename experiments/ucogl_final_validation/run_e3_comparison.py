"""E3 Runner: 8-Method Fair Orthogonal Comparison & Hierarchical Confirmatory Study (5 Data Seeds x 5 Train Seeds).

Strict scientific guarantees:
  1. Pilot HP Search uses strictly isolated pilot_data_seed=11 and pilot_train_seeds=[301, 302, 303] (Validation ONLY!).
  2. Confirmatory uses 5 brand-new independent Data Seeds [201..205] x 5 brand-new Train Seeds [1001..1005].
  3. ALL 8 methods share identical DGCE architecture (patch_size=4, patch_stride=2), identical data splits,
     identical optimizer/epochs, and IDENTICAL total MC budget B = R * M = 16 * 40 = 640
     (M1, M2, A1 use Task A TRUE Pooled 1 x 640; A2..A5, UCOGL use R=16 x M=40 = 640).
  4. Also runs explicit Pooled vs Ensemble distance ablation (M2_ensemble, A1_ensemble) at equal B=640,
     plus secondary `history_only` mode verification (where Oracle itself has P(Y|X, C) == P(Y|X)).
  5. Hierarchical statistical inference strictly clustered by `data_seed` with Holm correction.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.ucogl.losses import UCOGL_METHODS
from fdgnet.ucogl.statistics import (
    format_p,
    hierarchical_cluster_bootstrap_ci,
    hierarchical_paired_comparison,
    holm_adjust,
)
from fdgnet.ucogl.trainer import build_ucogl_dataset_bundle, train_and_eval_ucogl


PRIMARY_COMPARISONS = (
    ("UCOGL_vs_M1_global", "UCOGL", "M1_global_hard"),
    ("UCOGL_vs_M2_within", "UCOGL", "M2_within_hard"),
    ("UCOGL_vs_A2_soft_bce", "UCOGL", "A2_soft_bce"),
    ("UCOGL_vs_A3_weighted_hard", "UCOGL", "A3_weighted_hard"),
)

ABLATION_COMPARISONS = (
    ("UCOGL_vs_A1_hard_bce", "UCOGL", "A1_hard_bce"),
    ("UCOGL_vs_A4_weighted_soft_emp", "UCOGL", "A4_weighted_soft_emp"),
    ("UCOGL_vs_A5_selective_thresh", "UCOGL", "A5_selective_thresh"),
    ("A2_soft_vs_A1_hard_bce", "A2_soft_bce", "A1_hard_bce"),
    ("A1_hard_bce_vs_M2_hinge", "A1_hard_bce", "M2_within_hard"),
)


def _extract_row(res: Dict[str, Any], method_tag: str) -> Dict[str, Any]:
    return {
        "mechanism": res["mechanism"],
        "task_mode": res["task_mode"],
        "method": method_tag,
        "point_dist_source": res["point_dist_source"],
        "data_seed": res["data_seed"],
        "train_seed": res["train_seed"],
        "total_mc_budget": res["total_mc_budget"],
        "within_c_spearman": res["test"]["within_c_spearman"],
        "within_c_kendall": res["test"]["within_c_kendall"],
        "within_c_pairwise_acc": res["test"]["within_c_pairwise_acc"],
        "within_c_precision@3": res["test"]["within_c_precision@3"],
        "within_c_precision@5": res["test"]["within_c_precision@5"],
        "within_c_local_dist@3": res["test"]["within_c_local_dist@3"],
        "within_c_local_regret@3": res["test"]["within_c_local_regret@3"],
        "within_c_local_w1@3": res["test"].get("within_c_local_w1@3", float("nan")),
        "cross_c_spearman": res["test"]["cross_c_spearman"],
        "active_fraction": res["telemetry"]["active_fraction_mean"],
        "mean_weight": res["telemetry"]["mean_weight"],
        "train_order_err": res["telemetry"]["train_order_err_mean"],
        "mean_grad_norm": res["telemetry"]["mean_grad_norm"],
        "runtime_sec": res["runtime"]["total_sec"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pilot", "confirmatory", "all"), default="all")
    args = parser.parse_args()

    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/ucogl_final_validation/e3_comparison.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "reports/ucogl_final_validation/e3_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = PROJECT_ROOT / "outputs/ucogl_final_validation/runs/e3"
    run_root.mkdir(parents=True, exist_ok=True)

    metric = str(cfg["primary_metric"])
    alphas = tuple(float(a) for a in cfg["traj_alphas"])
    ds_cfg = cfg["dataset"]
    p_mode = str(cfg["primary_task_mode"])
    s_mode = str(cfg["secondary_task_mode"])
    hp_path = out_dir / "e3_selected_hyperparams_val_only.json"

    # --- STAGE A: Validation-Only Hyperparameter Selection on STRICTLY ISOLATED Pilot Seed ---
    if args.stage in ("pilot", "all"):
        print(f"[E3 | PILOT HP SEARCH] Isolated data_seed={cfg['pilot_data_seed']}, train_seeds={cfg['pilot_train_seeds']} (Validation ONLY)...", flush=True)
        hp_rows: List[Dict[str, Any]] = []
        selected: Dict[str, Any] = {}
        p_dseed = int(cfg["pilot_data_seed"])
        p_tseeds = [int(s) for s in cfg["pilot_train_seeds"]]

        # Pool validation score across representative pilot mechanisms (gaussian_var, gaussian_coupling)
        # so we freeze ONE clean global hyperparameter setting for UCOGL (preventing per-mechanism overfitting!)
        pilot_mechs = ["gaussian_var", "gaussian_coupling"]
        pilot_bundles = {
            m: build_ucogl_dataset_bundle(mechanism=m, task_mode=p_mode, metric=metric, traj_alphas=alphas, data_seed=p_dseed, **ds_cfg)
            for m in pilot_mechs
        }

        # 1. Select temperature tau_temp via A2_soft_bce (shared fairly by A1..A5 & UCOGL)
        best_tau, best_tau_sc = 0.15, -999.0
        for tau in cfg["hp_grid"]["tau_temp"]:
            vals = []
            for m, ub in pilot_bundles.items():
                for ts in p_tseeds:
                    rd = run_root / "pilot_hp" / m / f"tau_{tau}" / f"ts_{ts}"
                    r = train_and_eval_ucogl(ub, cfg, "A2_soft_bce", train_seed=ts, run_dir=rd, tau_temp=float(tau), compute_local_w1=False, resume=True)
                    vals.append(float(r["validation"]["within_c_spearman"]))
            mv = float(np.nanmean(vals))
            hp_rows.append({"param_group": "tau_temp", "tau_temp": tau, "gamma": None, "delta": None, "selective_tau": None, "val_within_c_spearman": mv})
            if mv > best_tau_sc:
                best_tau_sc, best_tau = mv, float(tau)

        # 2. Select UCOGL (gamma, delta) strictly on Validation split
        best_g, best_d, best_u_sc = 1.0, 0.10, -999.0
        for g in cfg["hp_grid"]["gamma"]:
            for d in cfg["hp_grid"]["delta"]:
                vals, act_l = [], []
                for m, ub in pilot_bundles.items():
                    for ts in p_tseeds:
                        rd = run_root / "pilot_hp" / m / f"ucogl_g{g}_d{d}" / f"ts_{ts}"
                        r = train_and_eval_ucogl(ub, cfg, "UCOGL", train_seed=ts, run_dir=rd, tau_temp=best_tau, gamma=float(g), delta=float(d), compute_local_w1=False, resume=True)
                        vals.append(float(r["validation"]["within_c_spearman"]))
                        act_l.append(float(r["telemetry"]["active_fraction_mean"]))
                mv = float(np.nanmean(vals))
                hp_rows.append({"param_group": "ucogl_gamma_delta", "tau_temp": best_tau, "gamma": g, "delta": d, "selective_tau": None, "val_within_c_spearman": mv, "active_fraction": float(np.nanmean(act_l))})
                if mv > best_u_sc:
                    best_u_sc, best_g, best_d = mv, float(g), float(d)

        # 3. Select A5 selective_tau strictly on Validation split
        best_st, best_st_sc = 0.85, -999.0
        for stau in cfg["hp_grid"]["selective_tau"]:
            vals, act_l = [], []
            for m, ub in pilot_bundles.items():
                for ts in p_tseeds:
                    rd = run_root / "pilot_hp" / m / f"a5_st{stau}" / f"ts_{ts}"
                    r = train_and_eval_ucogl(ub, cfg, "A5_selective_thresh", train_seed=ts, run_dir=rd, tau_temp=best_tau, selective_tau=float(stau), compute_local_w1=False, resume=True)
                    vals.append(float(r["validation"]["within_c_spearman"]))
                    act_l.append(float(r["telemetry"]["active_fraction_mean"]))
            mv = float(np.nanmean(vals))
            hp_rows.append({"param_group": "a5_selective_tau", "tau_temp": best_tau, "gamma": None, "delta": None, "selective_tau": stau, "val_within_c_spearman": mv, "active_fraction": float(np.nanmean(act_l))})
            if mv > best_st_sc:
                best_st_sc, best_st = mv, float(stau)

        selected = {
            "tau_temp": best_tau,
            "gamma": best_g,
            "delta": best_d,
            "selective_tau": best_st,
            "pilot_data_seed": p_dseed,
            "pilot_train_seeds": p_tseeds,
            "val_scores": {"tau_temp": best_tau_sc, "ucogl": best_u_sc, "a5": best_st_sc},
        }
        hp_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame(hp_rows).to_csv(out_dir / "e3_val_hp_search.csv", index=False)
        print(f"  [E3 | FROZEN GLOBAL HP] tau_temp={best_tau}, gamma={best_g}, delta={best_d}, selective_tau={best_st}", flush=True)
        if args.stage == "pilot":
            return

    # --- STAGE B: Confirmatory 5 Data Seeds x 5 Train Seeds across all 8 Orthogonal Methods ---
    sel = json.loads(hp_path.read_text(encoding="utf-8"))
    tau_temp = float(sel["tau_temp"])
    gamma = float(sel["gamma"])
    delta = float(sel["delta"])
    sel_tau = float(sel["selective_tau"])

    c_dseeds = [int(s) for s in cfg["confirmatory_data_seeds"]]
    c_tseeds = [int(s) for s in cfg["confirmatory_train_seeds"]]

    raw_rows: List[Dict[str, Any]] = []
    pe_ablation_rows: List[Dict[str, Any]] = []
    hist_only_rows: List[Dict[str, Any]] = []

    print(
        f"[E3 | CONFIRMATORY] 8 Orthogonal Methods x {len(c_dseeds)} Data Seeds x {len(c_tseeds)} Train Seeds "
        f"(Equal MC Budget B={ds_cfg['n_reps']*ds_cfg['mc_per_rep']}, mode='{p_mode}')...",
        flush=True,
    )

    for mech in cfg["mechanisms"]:
        for ds in c_dseeds:
            ub = build_ucogl_dataset_bundle(mechanism=mech, task_mode=p_mode, metric=metric, traj_alphas=alphas, data_seed=ds, **ds_cfg)
            for meth in UCOGL_METHODS:
                for ts in c_tseeds:
                    rd = run_root / "confirmatory" / p_mode / mech / f"ds_{ds}" / meth / f"ts_{ts}"
                    save_snap = (ds == c_dseeds[0] and ts == c_tseeds[0] and meth == "UCOGL")
                    res = train_and_eval_ucogl(
                        ub, cfg, meth, train_seed=ts, run_dir=rd,
                        tau_temp=tau_temp, gamma=gamma, delta=delta, selective_tau=sel_tau,
                        point_dist_source="pooled", save_triplet_snapshot=save_snap, resume=True,
                    )
                    raw_rows.append(_extract_row(res, meth))

            # Explicit Pooled vs Ensemble distance ablation at identical B=640 (first 3 train seeds)
            for base_m in ("M2_within_hard", "A1_hard_bce"):
                for ts in c_tseeds[:3]:
                    rd_e = run_root / "pooled_vs_ens" / p_mode / mech / f"ds_{ds}" / f"{base_m}_ensemble" / f"ts_{ts}"
                    res_e = train_and_eval_ucogl(
                        ub, cfg, base_m, train_seed=ts, run_dir=rd_e,
                        tau_temp=tau_temp, point_dist_source="ensemble", resume=True,
                    )
                    pe_ablation_rows.append(_extract_row(res_e, f"{base_m}_ensemble"))
                    # Paired pooled run already computed above
                    rd_p = run_root / "confirmatory" / p_mode / mech / f"ds_{ds}" / base_m / f"ts_{ts}"
                    res_p = json.loads((rd_p / "metrics.json").read_text(encoding="utf-8"))
                    pe_ablation_rows.append(_extract_row(res_p, f"{base_m}_pooled"))

        df_m = pd.DataFrame([r for r in raw_rows if r["mechanism"] == mech])
        s_str = ", ".join(f"{m[:6]}={df_m[df_m['method']==m]['within_c_spearman'].mean():.3f}" for m in UCOGL_METHODS)
        print(f"  [E3 {p_mode} | {mech:18s}] Within-C rho: {s_str} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Secondary `history_only` verification (Oracle itself has dependency_mode='history_only', zero hidden C!)
    print(f"[E3 | SECONDARY MODE '{s_mode}'] Verifying core methods on zero-hidden-C history_only datasets...", flush=True)
    hist_methods = ("M1_global_hard", "M2_within_hard", "A1_hard_bce", "A2_soft_bce", "A3_weighted_hard", "UCOGL")
    for mech in cfg["mechanisms"]:
        for ds in c_dseeds:
            ub_h = build_ucogl_dataset_bundle(mechanism=mech, task_mode=s_mode, metric=metric, traj_alphas=alphas, data_seed=ds, **ds_cfg)
            for meth in hist_methods:
                for ts in c_tseeds[:3]:
                    rd = run_root / "confirmatory" / s_mode / mech / f"ds_{ds}" / meth / f"ts_{ts}"
                    res = train_and_eval_ucogl(
                        ub_h, cfg, meth, train_seed=ts, run_dir=rd,
                        tau_temp=tau_temp, gamma=gamma, delta=delta, selective_tau=sel_tau,
                        point_dist_source="pooled", resume=True,
                    )
                    hist_only_rows.append(_extract_row(res, meth))
        df_hm = pd.DataFrame([r for r in hist_only_rows if r["mechanism"] == mech])
        s_str = ", ".join(f"{m[:6]}={df_hm[df_hm['method']==m]['within_c_spearman'].mean():.3f}" for m in hist_methods)
        print(f"  [E3 {s_mode}    | {mech:18s}] Within-C rho: {s_str} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_raw = pd.DataFrame(raw_rows)
    df_pe = pd.DataFrame(pe_ablation_rows)
    df_hist = pd.DataFrame(hist_only_rows)
    df_raw.to_csv(out_dir / "e3_confirmatory_raw.csv", index=False)
    df_pe.to_csv(out_dir / "e3_pooled_vs_ensemble_ablation.csv", index=False)
    df_hist.to_csv(out_dir / "e3_history_only_raw.csv", index=False)

    # Hierarchical Cluster Summary & Paired Statistical Inference (strictly clustered by data_seed!)
    agg_rows: List[Dict[str, Any]] = []
    test_rows: List[Dict[str, Any]] = []
    for mech in cfg["mechanisms"]:
        sub_m = df_raw[df_raw["mechanism"] == mech]
        for meth in UCOGL_METHODS:
            sm = sub_m[sub_m["method"] == meth]
            ci_sp = hierarchical_cluster_bootstrap_ci(sm, "within_c_spearman", cluster_col="data_seed", seed=42)
            ci_ld = hierarchical_cluster_bootstrap_ci(sm, "within_c_local_dist@3", cluster_col="data_seed", seed=42)
            agg_rows.append(
                {
                    "mechanism": mech,
                    "task_mode": p_mode,
                    "method": meth,
                    "n_data_clusters": ci_sp["n_clusters"],
                    "n_total_runs": ci_sp["n_total_runs"],
                    "within_c_spearman_mean": ci_sp["mean"],
                    "within_c_spearman_std_total": ci_sp["std_total"],
                    "within_c_spearman_std_data": ci_sp["std_data_cluster"],
                    "within_c_spearman_std_train": ci_sp["std_train_within"],
                    "within_c_spearman_ci_low": ci_sp["ci_low"],
                    "within_c_spearman_ci_high": ci_sp["ci_high"],
                    "within_c_kendall_mean": float(sm["within_c_kendall"].mean()),
                    "within_c_pairwise_acc_mean": float(sm["within_c_pairwise_acc"].mean()),
                    "within_c_precision@3_mean": float(sm["within_c_precision@3"].mean()),
                    "within_c_local_dist@3_mean": ci_ld["mean"],
                    "within_c_local_regret@3_mean": float(sm["within_c_local_regret@3"].mean()),
                    "within_c_local_w1@3_mean": float(sm["within_c_local_w1@3"].mean()),
                    "active_fraction_mean": float(sm["active_fraction"].mean()),
                    "mean_weight": float(sm["mean_weight"].mean()),
                    "runtime_sec_mean": float(sm["runtime_sec"].mean()),
                }
            )

        for family, comps in (("primary", PRIMARY_COMPARISONS), ("ablation", ABLATION_COMPARISONS)):
            for cname, ma, mb in comps:
                for met_col in ("within_c_spearman", "within_c_local_dist@3", "within_c_pairwise_acc"):
                    tres = hierarchical_paired_comparison(
                        sub_m[sub_m["method"] == ma], sub_m[sub_m["method"] == mb],
                        value_col=met_col, cluster_col="data_seed", unit_col="train_seed", seed=42,
                    )
                    test_rows.append({"mechanism": mech, "family": family, "comparison": cname, "metric": met_col, **tres})

    # Secondary history_only summary & tests
    hist_agg_rows, hist_test_rows = [], []
    for mech in cfg["mechanisms"]:
        sub_h = df_hist[df_hist["mechanism"] == mech]
        for meth in hist_methods:
            sm = sub_h[sub_h["method"] == meth]
            ci_sp = hierarchical_cluster_bootstrap_ci(sm, "within_c_spearman", cluster_col="data_seed", seed=42)
            hist_agg_rows.append(
                {
                    "mechanism": mech, "task_mode": s_mode, "method": meth,
                    "within_c_spearman_mean": ci_sp["mean"], "within_c_spearman_std_data": ci_sp["std_data_cluster"],
                    "within_c_spearman_ci_low": ci_sp["ci_low"], "within_c_spearman_ci_high": ci_sp["ci_high"],
                    "within_c_kendall_mean": float(sm["within_c_kendall"].mean()),
                    "within_c_pairwise_acc_mean": float(sm["within_c_pairwise_acc"].mean()),
                    "within_c_local_dist@3_mean": float(sm["within_c_local_dist@3"].mean()),
                }
            )
        for cname, ma, mb in PRIMARY_COMPARISONS:
            tres = hierarchical_paired_comparison(
                sub_h[sub_h["method"] == ma], sub_h[sub_h["method"] == mb],
                value_col="within_c_spearman", cluster_col="data_seed", unit_col="train_seed", seed=42,
            )
            hist_test_rows.append({"mechanism": mech, "task_mode": s_mode, "comparison": cname, "metric": "within_c_spearman", **tres})

    df_agg = pd.DataFrame(agg_rows)
    df_tst = pd.DataFrame(test_rows)
    # Holm correction strictly within each (family, metric) across mechanisms & comparisons
    df_tst["p_holm_ttest_cluster"] = np.nan
    df_tst["p_holm_sign_flip_cluster"] = np.nan
    for (_, _), idxs in df_tst.groupby(["family", "metric"]).groups.items():
        df_tst.loc[idxs, "p_holm_ttest_cluster"] = holm_adjust(df_tst.loc[idxs, "p_ttest_cluster"].tolist())
        df_tst.loc[idxs, "p_holm_sign_flip_cluster"] = holm_adjust(df_tst.loc[idxs, "p_sign_flip_cluster"].tolist())
    df_tst["p_holm_ttest_fmt"] = df_tst["p_holm_ttest_cluster"].map(format_p)
    df_tst["p_holm_sf_fmt"] = df_tst["p_holm_sign_flip_cluster"].map(format_p)

    df_h_tst = pd.DataFrame(hist_test_rows)
    df_h_tst["p_holm_ttest_cluster"] = holm_adjust(df_h_tst["p_ttest_cluster"].tolist())

    df_agg.to_csv(out_dir / "e3_confirmatory_summary.csv", index=False)
    df_tst.to_csv(out_dir / "e3_hierarchical_paired_tests.csv", index=False)
    pd.DataFrame(hist_agg_rows).to_csv(out_dir / "e3_history_only_summary.csv", index=False)
    df_h_tst.to_csv(out_dir / "e3_history_only_paired_tests.csv", index=False)

    manifest = {
        "experiment": "E3_UCOGL_8Method_Orthogonal_Confirmatory",
        "start_utc": t_start,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "primary_metric": metric,
        "primary_task_mode": p_mode,
        "secondary_task_mode": s_mode,
        "selected_hyperparams_val_only": sel,
        "confirmatory_data_seeds": c_dseeds,
        "confirmatory_train_seeds": c_tseeds,
        "total_mc_budget_equal": int(ds_cfg["n_reps"]) * int(ds_cfg["mc_per_rep"]),
        "outputs": [
            "e3_selected_hyperparams_val_only.json",
            "e3_val_hp_search.csv",
            "e3_confirmatory_raw.csv",
            "e3_confirmatory_summary.csv",
            "e3_hierarchical_paired_tests.csv",
            "e3_pooled_vs_ensemble_ablation.csv",
            "e3_history_only_raw.csv",
            "e3_history_only_summary.csv",
            "e3_history_only_paired_tests.csv",
        ],
    }
    (out_dir / "manifest_e3.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[E3] Complete in {time.perf_counter()-t0:.1f}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
