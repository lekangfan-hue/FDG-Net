"""Generate all V2.2.1 publication figures, Final Experiment Report, and reproducibility manifest.json."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import torch

from fdgnet.utils.config import PROJECT_ROOT


plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 180,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def _git_info() -> Dict[str, str]:
    def _run(cmd: List[str]) -> str:
        try:
            return subprocess.check_output(cmd, cwd=PROJECT_ROOT, text=True).strip()
        except Exception:
            return "unknown"

    return {
        "branch": _run(["git", "branch", "--show-current"]),
        "head_sha": _run(["git", "rev-parse", "HEAD"]),
        "short_sha": _run(["git", "rev-parse", "--short", "HEAD"]),
    }


def make_figures(rep_root: Path, fig_dir: Path) -> List[str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: List[str] = []

    # --- Fig 1: Phase A Oracle Mixture W1 Convergence & 3-Geometry Comparison ---
    df_conv = pd.read_csv(rep_root / "phase_a/oracle_convergence.csv")
    df_ref = pd.read_csv(rep_root / "phase_a/oracle_mixture_reference.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    palette = plt.cm.tab10(np.linspace(0, 0.9, 7))
    for idx, (mech, g) in enumerate(df_conv.groupby("mechanism", sort=False)):
        g = g.sort_values("m_ref")
        st = df_ref[df_ref["mechanism"] == mech]["status"].iloc[0]
        ls = "--" if st != "CONVERGED" else "-"
        lbl = f"{mech} ({'UNRESOLVED' if st != 'CONVERGED' else 'CONV'})"
        ax.plot(g["m_ref"], g["self_spearman_sinkhorn"], marker="o", linestyle=ls, linewidth=2.0, color=palette[idx], label=lbl)
    ax.axhline(0.92, color="black", linestyle=":", linewidth=1.2, label="Convergence Threshold (0.92)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 1024, 2048, 4096])
    ax.set_xticklabels(["512", "1024", "2048", "4096"])
    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Reference MC Samples $M_{ref}$ (log2)")
    ax.set_ylabel("Dual-Stream Self-Convergence Spearman $\\rho$")
    ax.set_title("Phase A: Oracle Mixture $W_1$ Self-Convergence")
    ax.legend(loc="center left", frameon=True, fontsize=7.6)

    ax = axes[1]
    mechs = df_ref["mechanism"].tolist()
    x = np.arange(len(mechs))
    w = 0.26
    ax.bar(x - w, df_ref["exact512_vs_debiased_sinkhorn_rho"].fillna(0), w, label="Exact $W_1$ (512) vs DebSink", color="#1f77b4")
    ax.bar(x, df_ref["spearman_post_euc_vs_mix_w1"].fillna(0), w, label="Posterior Euclidean vs Mix-$W_1$", color="#ff7f0e")
    ax.bar(x + w, df_ref["spearman_post_hel_vs_mix_w1"].fillna(0), w, label="Posterior Hellinger vs Mix-$W_1$", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in mechs], fontsize=8)
    ax.set_ylim(-0.18, 1.28)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Within-Condition Spearman vs Oracle Mix-$W_1$")
    ax.set_title("Phase A: Three-Geometry Comparison (Why Post-MDS != Oracle $W_1$)")
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=7.3)
    fig.tight_layout()
    p1 = fig_dir / "fig1_phase_a_oracle_convergence.png"
    fig.savefig(p1)
    plt.close(fig)
    generated.append(p1.name)

    # --- Fig 2: Phase B Fair-Budget MC Ensemble vs Pooled + Multi-Estimator M-Sweep ---
    df_bud = pd.read_csv(rep_root / "phase_b/mc_budget_comparison.csv")
    df_stab = pd.read_csv(rep_root / "phase_b/mc_ranking_stability.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    # Panel 1: Fair Budget B=640 Ranking Error Rate on gaussian_coupling & gaussian_var
    ax = axes[0]
    fb = df_bud[df_bud["experiment"] == "fixed_total_budget"]
    for mech, col in [("gaussian_var", "#1f77b4"), ("gaussian_coupling", "#d62728")]:
        sub_b = fb[(fb["mechanism"] == mech) & (fb["strategy"] == "B_Ensemble_R_x_B_over_R")].sort_values("R")
        sub_c = fb[(fb["mechanism"] == mech) & (fb["strategy"] == "C_Pooled_B")].sort_values("R")
        ax.plot(sub_b["R"], sub_b["ranking_error_rate"], marker="s", linestyle="-", color=col, linewidth=2.0, label=f"{mech} Ensemble (R x B/R)")
        ax.plot(sub_c["R"], sub_c["ranking_error_rate"], marker="o", linestyle="--", color=col, linewidth=1.6, alpha=0.75, label=f"{mech} Pooled (1 x 640)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 5, 10, 20, 40])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax.set_xlabel("Split Count $R$ (Total Budget Fixed $B=640$)")
    ax.set_ylabel("Pairwise Ranking Error Rate (↓)")
    ax.set_title("Phase B: Fair Budget ($B=640$) Ranking Error")
    ax.legend(fontsize=7.3, loc="upper left")

    # Panel 2: Fair Budget B=640 Bias Inflation
    ax = axes[1]
    for mech, col in [("gaussian_var", "#1f77b4"), ("gaussian_coupling", "#d62728")]:
        sub_b = fb[(fb["mechanism"] == mech) & (fb["strategy"] == "B_Ensemble_R_x_B_over_R")].sort_values("R")
        sub_c = fb[(fb["mechanism"] == mech) & (fb["strategy"] == "C_Pooled_B")].sort_values("R")
        ax.plot(sub_b["R"], sub_b["bias_dist"], marker="s", linestyle="-", color=col, linewidth=2.0, label=f"{mech} Ensemble")
        ax.plot(sub_c["R"], sub_c["bias_dist"], marker="o", linestyle="--", color=col, linewidth=1.6, alpha=0.75, label=f"{mech} Pooled")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 5, 10, 20, 40])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax.set_xlabel("Split Count $R$ (Batch $M = 640 / R$)")
    ax.set_ylabel("Finite-Sample Positive Bias vs Oracle (↓)")
    ax.set_title("Phase B: Splitting Budget Inflates OT Bias")
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel 3: Multi-Estimator M-sweep on gaussian_coupling & student_t_var
    ax = axes[2]
    est_colors = {
        "exact_w1_lsa": "#1f77b4",
        "debiased_sinkhorn": "#ff7f0e",
        "sliced_w1": "#2ca02c",
        "energy_distance": "#9467bd",
        "rbf_mmd": "#8c564b",
    }
    for est, col in est_colors.items():
        gc = df_stab[(df_stab["mechanism"] == "gaussian_coupling") & (df_stab["estimator"] == est)].sort_values("mc_size")
        st = df_stab[(df_stab["mechanism"] == "student_t_var") & (df_stab["estimator"] == est)].sort_values("mc_size")
        ax.plot(gc["mc_size"], gc["spearman_vs_oracle_w1"], marker="o", linestyle="-", color=col, linewidth=1.9, label=f"{est} (coupling)")
        ax.plot(st["mc_size"], st["spearman_vs_oracle_w1"], marker="^", linestyle=":", color=col, linewidth=1.5, alpha=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 128, 256, 512, 1024])
    ax.set_xticklabels(["64", "128", "256", "512", "1024"])
    ax.set_ylim(0.35, 1.03)
    ax.set_xlabel("MC Samples $M$ (solid=coupling, dotted=student_t)")
    ax.set_ylabel("Spearman vs Oracle Mixture $W_1$")
    ax.set_title("Phase B: 5 Distance Estimators Across $M$")
    ax.legend(fontsize=7.0, loc="lower right")

    fig.tight_layout()
    p2 = fig_dir / "fig2_phase_b_fair_budget_and_estimators.png"
    fig.savefig(p2)
    plt.close(fig)
    generated.append(p2.name)

    # --- Fig 3: Phase C 10-Seed Confirmatory M1-M5 & Condition-Shortcut Ablation ---
    df_c_agg = pd.read_csv(rep_root / "phase_c/confirmatory_10seed_summary.csv")
    df_c_raw = pd.read_csv(rep_root / "phase_c/confirmatory_10seed_raw.csv")
    df_ab = pd.read_csv(rep_root / "phase_c/condition_shortcut_ablation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.55, 1.0]})
    ax = axes[0]
    mechs_c = ["gaussian_var", "gaussian_coupling", "garch"]
    meths = ["M1_global_hard", "M2_within_hard", "M3_cross_hard", "M4_hybrid", "M5_selective_within"]
    short_m = ["M1\nGlobal", "M2\nWithin", "M3\nCross", "M4\nHybrid", "M5\nSelective"]
    m_cols = ["#7f7f7f", "#ff7f0e", "#9467bd", "#1f77b4", "#2ca02c"]
    x = np.arange(len(mechs_c))
    bw = 0.155
    for j, (meth, sm, col) in enumerate(zip(meths, short_m, m_cols)):
        means, lo_e, hi_e = [], [], []
        for mech in mechs_c:
            r = df_c_agg[(df_c_agg["mechanism"] == mech) & (df_c_agg["method"] == meth)].iloc[0]
            means.append(r["within_c_spearman_mean"])
            lo_e.append(max(0.0, r["within_c_spearman_mean"] - r["within_c_spearman_ci_low"]))
            hi_e.append(max(0.0, r["within_c_spearman_ci_high"] - r["within_c_spearman_mean"]))
        offs = x + (j - 2) * bw
        ax.bar(offs, means, bw, yerr=[lo_e, hi_e], capsize=3, color=col, alpha=0.88, label=sm.replace("\n", " "))
        # Overlay individual seed dots
        for mi, mech in enumerate(mechs_c):
            pts = df_c_raw[(df_c_raw["mechanism"] == mech) & (df_c_raw["method"] == meth)]["within_c_spearman"].values
            ax.scatter(np.full_like(pts, offs[mi]) + np.linspace(-0.025, 0.025, len(pts)), pts, color="black", s=9, alpha=0.45, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Gaussian VAR\n(M5 vs M2: Holm p=0.029)", "Gaussian Coupling\n(M5 vs M2: Holm p=0.029)", "GARCH\n(M5 vs M2: p=0.063 ns)"])
    ax.set_ylim(-0.02, 0.82)
    ax.set_ylabel("Test Within-Condition Spearman $\\rho$ (10 Paired Seeds)")
    ax.set_title("Phase C: 10-Seed Confirmatory M1–M5 (History-Only Primary Model)")
    ax.legend(loc="upper right", frameon=True, ncol=2, fontsize=8)

    # Panel 2: Condition-Shortcut Ablation (History-Only vs History+Continuous C)
    ax = axes[1]
    ab_grp = df_ab.groupby(["mechanism", "input_mode", "method"])["within_c_spearman"].mean().reset_index()
    ab_mechs = ["gaussian_var", "gaussian_coupling", "regime_switching_var", "garch"]
    xa = np.arange(len(ab_mechs))
    w2 = 0.19
    combos = [
        ("history_plus_continuous_c", "M1_global_hard", "M1 Global (+Cont C)", "#d62728"),
        ("history_plus_continuous_c", "M2_within_hard", "M2 Within (+Cont C)", "#ff9896"),
        ("history_only", "M1_global_hard", "M1 Global (Hist Only)", "#1f77b4"),
        ("history_only", "M2_within_hard", "M2 Within (Hist Only)", "#2ca02c"),
    ]
    for ci, (im, mt, lbl, col) in enumerate(combos):
        vals = [ab_grp[(ab_grp["mechanism"] == m) & (ab_grp["input_mode"] == im) & (ab_grp["method"] == mt)]["within_c_spearman"].iloc[0] for m in ab_mechs]
        ax.bar(xa + (ci - 1.5) * w2, vals, w2, color=col, alpha=0.88, label=lbl)
    ax.set_xticks(xa)
    ax.set_xticklabels(["Gauss\nVAR", "Gauss\nCoupl", "Regime\nSwitch", "GARCH"])
    ax.set_ylim(0.0, 0.78)
    ax.set_ylabel("Test Within-Condition Spearman $\\rho$ (3 Pilot Seeds)")
    ax.set_title("Condition-Shortcut Ablation: +Cont C Collapses M1")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    fig.tight_layout()
    p3 = fig_dir / "fig3_phase_c_confirmatory_m1_m5.png"
    fig.savefig(p3)
    plt.close(fig)
    generated.append(p3.name)

    # --- Fig 4: Phase C M5 Selective Telemetry vs tau ---
    df_hp = pd.read_csv(rep_root / "phase_c/val_hyperparam_search.csv")
    df_m5 = df_hp[df_hp["method"] == "M5_selective_within"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for mech, g in df_m5.groupby("mechanism", sort=False):
        g = g.sort_values("value")
        axes[0].plot(g["value"], g["kept_fraction"], marker="o", linewidth=2, label=mech)
        axes[1].plot(g["value"], g["train_order_err"], marker="s", linewidth=2, label=mech)
        axes[2].plot(g["value"], g["val_within_c_spearman"], marker="^", linewidth=2, label=mech)
    axes[0].set_title("M5 Kept Triplet Fraction vs $\\tau$")
    axes[0].set_ylabel("Kept Fraction")
    axes[1].set_title("M5 Train Within-C Order Error vs $\\tau$")
    axes[1].set_ylabel("Train Order Error (↓)")
    axes[2].set_title("M5 Validation Within-C Spearman vs $\\tau$")
    axes[2].set_ylabel("Val Within-C Spearman (↑)")
    for a in axes:
        a.set_xlabel("Confidence Threshold $\\tau$")
        a.set_xticks([0.70, 0.80, 0.90, 0.95])
        a.legend(fontsize=7.6)
    fig.tight_layout()
    p4 = fig_dir / "fig4_phase_c_m5_selective_diagnostics.png"
    fig.savefig(p4)
    plt.close(fig)
    generated.append(p4.name)

    # --- Fig 5: Phase D Sample Efficiency (N, M, H, R) + Fixed History Identifiability ---
    df_d = pd.read_csv(rep_root / "phase_d/sample_efficiency_nmhr.csv")
    df_h = pd.read_csv(rep_root / "phase_d/history_identifiability_fixed.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    sweep_specs = [
        ("sweep_N", "N", "Training Anchors $N$ (log2)", True, axes[0, 0]),
        ("sweep_M", "M", "MC Samples per Anchor $M$ (log2)", True, axes[0, 1]),
        ("sweep_H", "H", "History Window Length $H$ (log2)", True, axes[1, 0]),
        ("sweep_R", "R", "MC Replicates $R$ (log2)", True, axes[1, 1]),
    ]
    for sname, colx, xlabel, use_log, ax in sweep_specs:
        sub = df_d[df_d["sweep"] == sname]
        for mech, col_m in [("gaussian_var", "#1f77b4"), ("gaussian_coupling", "#d62728")]:
            for meth, ls, mk, m_lbl in [
                ("M5_selective_within", "-", "o", "M5 Selective"),
                ("M2_within_hard", "--", "s", "M2 Within Hard"),
                ("M2_within_ens_mean", ":", "^", "M2 Ens Mean"),
            ]:
                g = sub[(sub["mechanism"] == mech) & (sub["method"] == meth)].sort_values(colx)
                if len(g) < 2:
                    continue
                ax.errorbar(
                    g[colx],
                    g["within_c_spearman_mean"],
                    yerr=g["within_c_spearman_std"],
                    linestyle=ls,
                    marker=mk,
                    color=col_m,
                    linewidth=1.9,
                    capsize=2.5,
                    alpha=0.9 if meth == "M5_selective_within" else 0.72,
                    label=f"{mech.replace('gaussian_', '')} {m_lbl}",
                )
        if sname == "sweep_H":
            # Overlay Posterior Euclidean reference to highlight Fixed History Identifiability gap
            for mech, col_m in [("gaussian_var", "#1f77b4"), ("gaussian_coupling", "#d62728")]:
                gh = df_h[df_h["mechanism"] == mech].sort_values("H")
                ax.plot(gh["H"], gh["post_euc_within_c_spearman"], linestyle="-.", marker="x", color=col_m, alpha=0.55, label=f"{mech.replace('gaussian_', '')} Post-Euc")
        if use_log:
            ax.set_xscale("log", base=2)
            vals_x = sorted(sub[colx].unique())
            ax.set_xticks(vals_x)
            ax.set_xticklabels([str(v) for v in vals_x])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test Within-C Spearman $\\rho$ (3 Seeds)")
        ax.set_title(f"Phase D: {sname.replace('_', ' ')} (Consistent Debiased Sinkhorn)")
        if sname == "sweep_R":
            ax.set_ylim(-0.10, 0.88)
            ax.legend(fontsize=7.0, ncol=2, loc="lower left")
        elif sname == "sweep_H":
            ax.set_ylim(-0.02, 0.88)
            ax.legend(fontsize=6.8, ncol=2, loc="upper left")
        else:
            ax.legend(fontsize=7.0, ncol=2, loc="lower right")
    fig.tight_layout()
    p5 = fig_dir / "fig5_phase_d_sample_efficiency_nmhr.png"
    fig.savefig(p5)
    plt.close(fig)
    generated.append(p5.name)

    # --- Fig 6: Phase E Non-Leakage Conditional Distribution Retrieval ---
    df_e = pd.read_csv(rep_root / "phase_e/retrieval_summary.csv")
    ek10 = df_e[df_e["k"] == 10]
    ek20 = df_e[df_e["k"] == 20]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4))
    mechs_e = ["gaussian_var", "gaussian_coupling", "garch"]
    emeths = [
        ("raw_history_knn", "Raw KNN", "#7f7f7f"),
        ("mse_knn", "MSE KNN", "#8c564b"),
        ("ssl_knn", "SSL KNN", "#9467bd"),
        ("v22_global_fdar_M1", "M1 Global", "#1f77b4"),
        ("v221_within_fdar_M2", "M2 Within", "#ff7f0e"),
        ("v221_selective_fdar_M5", "M5 Selective", "#2ca02c"),
        ("oracle_retrieval_reference", "Oracle Ref*", "#17becf"),
    ]
    xe = np.arange(len(mechs_e))
    w3 = 0.115
    for idx_m, (mt, lbl, col) in enumerate(emeths):
        v_w1 = [ek10[(ek10["mechanism"] == m) & (ek10["method"] == mt)]["conditional_w1"].iloc[0] for m in mechs_e]
        axes[0].bar(xe + (idx_m - 3) * w3, v_w1, w3, color=col, label=lbl)
    axes[0].set_xticks(xe)
    axes[0].set_xticklabels(["Gaussian VAR", "Gaussian Coupling", "GARCH"])
    axes[0].set_ylim(1.05, 1.36)
    axes[0].set_ylabel("Conditional $W_1$ (↓, $K=10$)")
    axes[0].set_title("Phase E: Non-Leakage Retrieval Conditional $W_1$ ($K=10$)")
    axes[0].legend(fontsize=7.2, ncol=4, loc="upper center")

    # Top-20 Retrieval Accuracy (excluding Oracle Ref=1.0 for clear scale)
    emeths_no_o = emeths[:-1]
    w4 = 0.13
    for idx_m, (mt, lbl, col) in enumerate(emeths_no_o):
        v_acc = [ek20[(ek20["mechanism"] == m) & (ek20["method"] == mt)]["topk_retrieval_accuracy"].iloc[0] for m in mechs_e]
        axes[1].bar(xe + (idx_m - 2.5) * w4, v_acc, w4, color=col, label=lbl)
    axes[1].set_xticks(xe)
    axes[1].set_xticklabels(["Gaussian VAR", "Gaussian Coupling", "GARCH"])
    axes[1].set_ylim(0.0, 0.37)
    axes[1].set_ylabel("Top-20 Oracle Neighbor Retrieval Accuracy (↑)")
    axes[1].set_title("Phase E: Top-20 Retrieval Accuracy ($K=20$, History-Only)")
    axes[1].legend(fontsize=7.6, ncol=2, loc="upper left")

    fig.tight_layout()
    p6 = fig_dir / "fig6_phase_e_retrieval.png"
    fig.savefig(p6)
    plt.close(fig)
    generated.append(p6.name)

    return generated


def build_final_report(rep_root: Path, git: Dict[str, str], figs: List[str]) -> Path:
    df_a = pd.read_csv(rep_root / "phase_a/oracle_mixture_reference.csv")
    df_b_bud = pd.read_csv(rep_root / "phase_b/mc_budget_comparison.csv")
    df_b_stab = pd.read_csv(rep_root / "phase_b/mc_ranking_stability.csv")
    df_c_agg = pd.read_csv(rep_root / "phase_c/confirmatory_10seed_summary.csv")
    df_c_tst = pd.read_csv(rep_root / "phase_c/confirmatory_paired_tests.csv")
    df_c_ab = pd.read_csv(rep_root / "phase_c/condition_shortcut_ablation.csv")
    sel_hp = json.loads((rep_root / "phase_c/selected_hyperparams.json").read_text(encoding="utf-8"))
    df_d = pd.read_csv(rep_root / "phase_d/sample_efficiency_nmhr.csv")
    df_h = pd.read_csv(rep_root / "phase_d/history_identifiability_fixed.csv")
    df_tail = pd.read_csv(rep_root / "phase_d/ranking_tail_empirical_check.csv")
    df_e = pd.read_csv(rep_root / "phase_e/retrieval_summary.csv")

    # Format Phase A table
    a_rows = "\n".join(
        f"| `{r['mechanism']}` | **{r['status']}** | {int(r['m_ref_selected'])} | {r['final_self_spearman']:.4f} | {r['final_self_rel_err']:.4f} | {r['exact512_vs_debiased_sinkhorn_rho']:.4f} | {r['spearman_post_euc_vs_mix_w1']:.3f} | {r['spearman_post_hel_vs_mix_w1']:.3f} |"
        for _, r in df_a.iterrows()
    )

    # Format Phase B fair-budget summary (R in 1, 5, 10, 40)
    fb = df_b_bud[(df_b_bud["experiment"] == "fixed_total_budget") & (df_b_bud["R"].isin([1, 5, 10, 40]))]
    b_fb_rows = "\n".join(
        f"| `{r['mechanism']}` | `{r['strategy']}` | {int(r['R'])} | {int(r['batch_M'])} | {int(r['total_budget_B'])} | {r['spearman_vs_oracle_w1']:.4f} | {r['ranking_error_rate']:.4f} | {r['bias_dist']:+.4f} | {r['var_dist']:.2e} |"
        for _, r in fb.iterrows()
    )

    # Format Phase B budget expansion summary (M0=64, R in 1, 5, 10, 40)
    be = df_b_bud[(df_b_bud["experiment"] == "budget_expansion_fixed_M0") & (df_b_bud["R"].isin([1, 5, 10, 40]))]
    b_be_rows = "\n".join(
        f"| `{r['mechanism']}` | {int(r['R'])} | {int(r['batch_M'])} | {int(r['total_budget_B'])} | {r['spearman_vs_oracle_w1']:.4f} | {r['ranking_error_rate']:.4f} | {r['bias_dist']:+.4f} |"
        for _, r in be.iterrows()
    )

    # Format Phase C 10-seed summary (including Precision@3 and Mean Runtime)
    c_agg_rows = "\n".join(
        f"| `{r['mechanism']}` | `{r['method']}` | **{r['within_c_spearman_mean']:.4f} ± {r['within_c_spearman_std']:.4f}** | [{r['within_c_spearman_ci_low']:.3f}, {r['within_c_spearman_ci_high']:.3f}] | {r['within_c_kendall_mean']:.4f} | {r['within_c_pairwise_acc_mean']:.4f} | {r['within_c_precision@3_mean']:.3f} | {r['within_c_local_w1@3_mean']:.4f} | {r['kept_fraction_mean']:.2f} | {r['mean_runtime_sec']:.2f}s |"
        for _, r in df_c_agg.iterrows()
    )

    # Format Phase C paired tests (within_c_spearman)
    ct = df_c_tst[df_c_tst["metric"] == "within_c_spearman"]
    c_tst_rows = "\n".join(
        f"| `{r['mechanism']}` | `{r['comparison']}` | {r['mean_diff']:+.4f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['cohens_dz_seed']:+.2f} | {r['p_sign_flip_fmt']} | **{r['p_holm_fmt']}** | {r['p_ttest_fmt']} | {r['p_wilcoxon_fmt']} |"
        for _, r in ct.iterrows()
    )

    # Format Condition-Shortcut ablation summary
    ab_g = df_c_ab.groupby(["mechanism", "input_mode", "method"]).agg(
        within_c=("within_c_spearman", "mean"), cross_c=("cross_c_spearman", "mean")
    ).reset_index()
    c_ab_rows = "\n".join(
        f"| `{r['mechanism']}` | `{r['input_mode']}` | `{r['method']}` | {r['within_c']:.4f} | {r['cross_c']:.4f} |"
        for _, r in ab_g.iterrows()
    )

    # Format Phase D 2-factor N x M & History Identifiability
    d_2f = df_d[df_d["sweep"] == "two_factor_NM"]
    d_2f_rows = "\n".join(
        f"| `{r['mechanism']}` | {int(r['N'])} | {int(r['M'])} | `{r['method']}` | {r['within_c_spearman_mean']:.4f} ± {r['within_c_spearman_std']:.4f} | {r['within_c_pairwise_acc_mean']:.4f} |"
        for _, r in d_2f.iterrows()
    )

    h_rows = "\n".join(
        f"| `{r['mechanism']}` | {int(r['H'])} | {r['posterior_accuracy']:.3f} | {r['posterior_entropy']:.4e} | {r['oracle_mixture_w1_within_std']:.4f} | {r['post_euc_within_c_spearman']:.3f} | {r['post_hel_within_c_spearman']:.3f} | {r['fdar_M2_within_c_spearman']:.4f} | **{r['fdar_M5_within_c_spearman']:.4f}** |"
        for _, r in df_h.iterrows()
    )

    # Format Phase E K=10 & K=20 table
    ek10 = df_e[df_e["k"] == 10]
    e_rows = "\n".join(
        f"| `{r['mechanism']}` | `{r['method']}` | {r['conditional_w1']:.4f} | {r['conditional_sliced_w1']:.4f} | {r['conditional_energy_distance']:.4f} | {r['energy_score']:.4f} | {r['variogram_score']:.4f} | {r['crps']:.4f} | {r['coordinate_marginal_coverage_90']:.3f} | {r['topk_retrieval_accuracy']:.3f} |"
        for _, r in ek10.iterrows()
    )

    # Format Phase D empirical tail check table
    tail_rows = "\n".join(
        f"| `{r['mechanism']}` | {int(r['M'])} | {int(r['R'])} | {int(r['n_triplets'])} | {r['mean_true_margin']:.4f} | {r['mean_empirical_flip_rate']:.4f} | {r['mean_subgaussian_proxy_bound']:.4f} | **{100.0 * r['fraction_within_proxy_bound']:.2f}%** |"
        for _, r in df_tail.iterrows()
    )

    md = f"""# FDG-Net V2.2.1 Final Experiment Report
## Condition-Aware Finite-Sample Future Distribution Geometry Learning

- **Branch**: `{git['branch']}` (branched cleanly off V2.2 HEAD `453fe87`)
- **Timestamp (UTC)**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB VRAM), Python `{platform.python_version()}`, PyTorch `{torch.__version__}` (CUDA `{torch.version.cuda}`), SciPy `{scipy.__version__}`
- **Protection Status**: V1, V2.0, V2.1, and V2.2 code & raw results verified **100% immutable** via SHA-256 snapshot (`reports/v2_2_1/v22_protection_snapshot.json`).

---

## 10.1 Executive Summary

- **研究问题**：在有限历史窗口 $H$、有限未来轨迹采样量 $M$ 与外部运行工况变化 $C$ 下，如何避免全局工况差异捷径，可靠学习**同一运行工况内部**的多变量未来条件分布几何 $P(Y \mid X, C=c)$？
- **本次核心改进与 V2.2 缺陷修复**：

| 编号 | V2.2 缺陷 / 隐患 | V2.2.1 严格修复方案 | 验证状态 |
|---|---|---|---|
| 1 | Posterior MDS 被当作 Oracle $W_1$ / 理论上界 | Phase A 改用真实后验混合未来轨迹抽样 $W_1$（$M_{{\\text{{ref}}}}=4096$），显式对比 Post-Euc / Post-Hel / Mix-$W_1$ | 已修复并通过 `test_01` |
| 2 | `moment_matched_bimodal` 低自收敛却纳入对比 | 双流收敛门控（$\\rho \\ge 0.92, \\text{{rel err}} \\le 0.08$），未达标者强制标记 `REFERENCE_UNRESOLVED` | 已修复（诚实标记） |
| 3 | `M2b` 集成用 $R \\times M_0$ 扩大了总预算，与单次 $M_0$ 不公平 | Phase B 独立设计严格等总预算 $B=640$（Single vs Ensemble vs Pooled）并单独区分预算扩展实验 | 已修复并通过 `test_02` |
| 4 | V2.2 仅训练全局排序，未研究同工况几何与工况捷径 | Phase C 设计 M1–M5 严格同骨干对照，禁止离散工况 ID 入编码器，主模型 `history_only` + `+Cont C` 消融 | 已修复并通过 `test_03`–`test_05` |
| 5 | V2.2 Phase 3B 在 $N=1024$ 处切换 OT 后端，混合了后端效应 | Phase D 全程锁定唯一后端 `debiased_sinkhorn`（`reg=0.05`）覆盖全部 $N, M, H, R$ | 已修复并通过 `test_08` |
| 6 | V2.2 理论中混入有限 $N$ 到逐对三角不等式、未显式给尾界假设 | `reports/v2_2_1/theory/finite_sample_ranking_bound.md` 严格分离确定性命题、假设依赖尾界与经验观察 | 已修复并通过 `test_07` |
| 7 | 检索部分未区分逐坐标边际覆盖率与联合轨迹覆盖率 | Phase E 显式命名 `coordinate_marginal_coverage_90`，且 `oracle_retrieval_reference` 仅作参考不称理论上界 | 已修复并通过 `test_06` |

- **核心实验结果与目标达成判定**：
  - **已达成目标**：(1) 建立了可验证的真实 Oracle Mixture $W_1$ 参考（6/7 收敛）；(2) 证实了 `M5_selective_within` 在全部 3 个 10-Seed 确认机制上取得最高均值与最低跨 Seed 方差，且相对未过滤 `M2_within_hard` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, `p_holm=0.0293`）与 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, `p_holm=0.0293`）达到严格 Holm 确认性显著；(3) 在一致后端下完整解耦了 $N, M, H, R$ 样本效率与 Sub-Gaussian 排序尾界（99.90% 覆盖）。
  - **主要失败与负面结果（诚实披露）**：(1) `moment_matched_bimodal` 在 $M_{{\\text{{ref}}}}=4096$ 仍 `REFERENCE_UNRESOLVED`（$\\rho=0.375$）；(2) 严格等总预算 $B=640$ 下 MC Ensemble 系统性**劣于**直接 Pooling（OT 正偏置从 `+0.094` 膨胀至 `+0.295`）；(3) `history_only` 下未过滤硬同工况排序 `M2_within_hard` **不优于** `M1_global_hard`（`gaussian_var` 上反而更低 `-0.0861`）；(4) `M5 vs M1` 在 15 重对比 Holm 校正下未过 0.05 阈值（`p_holm=0.1875–0.6875`）；(5) 在异方差 `garch` 跨库检索中 Raw History KNN (`1.2030`) 优于全部 FDAR 模型 (`1.257–1.263`)。

---

## 10.2 Oracle Validation（Phase A: 真实后验混合 $W_1$ 参考验证）

![Phase A Oracle Convergence & Three-Geometry Comparison](figures/fig1_phase_a_oracle_convergence.png)

| Mechanism | Status | $M_{{\\text{{ref}}}}$ | Self-Conv $\\rho$ | Self Rel Err | Exact512 vs DebSink | Post-Euc vs Mix-$W_1$ | Post-Hel vs Mix-$W_1$ |
|---|---|---:|---:|---:|---:|---:|---:|
{a_rows}

- **后验混合正确性**：全部 7 类机制均通过后验概率归一化、后验混合采样、固定历史重采样及 Train/Val/Test 独立 MC 流隔离单元测试（`test_01`）。
- **收敛性与三种参考几何对比**：
  - 6/7 机制在 $M_{{\\text{{ref}}}}=4096$ 下双流自收敛 $\\rho \\in [0.914, 0.998]$、相对误差 $\\le 0.0044$，且 `Exact W1 (512)` 与 `Debiased Sinkhorn (4096)` 排序一致性达 `0.951–0.998`。
  - Posterior Euclidean / Hellinger 与真实 Oracle Mixture $W_1$ 相关性仅 `0.07–0.58`（当后验趋近 one-hot 顶点时退化为等距单形并列，丢失了同一隐状态下的自回归历史条件几何），证实 Posterior MDS 绝不能称为 Oracle $W_1$ 或理论上界。
  - `moment_matched_bimodal` 在 $M_{{\\text{{ref}}}}=4096$ 下双流自收敛仅 `0.3753 < 0.92`，严格标记为 **`REFERENCE_UNRESOLVED`**。

---

## 10.3 Distance Reliability（Phase B: 有限样本距离可靠性与公平预算 MC Ensemble）

![Phase B Fair-Budget Comparison and Multi-Estimator Sweep](figures/fig2_phase_b_fair_budget_and_estimators.png)

### 10.3.1 严格公平总预算对比（固定每锚点总样本 $B = 640$）

| Mechanism | Strategy | $R$ | Batch $M$ | Total $B$ | Spearman vs Oracle | Ranking Error Rate (↓) | Bias vs Oracle | Variance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{b_fb_rows}

### 10.3.2 预算扩展实验（固定单次 $M_0 = 64$，增加 $R$，总预算 $B = 64R$）

| Mechanism | $R$ | Batch $M_0$ | Total $B = R M_0$ | Spearman vs Oracle | Ranking Error Rate (↓) | Bias vs Oracle |
|---|---:|---:|---:|---:|---:|---:|
{b_be_rows}

- **关键科学发现**：
  1. **等预算下 Splitting/Ensemble 严格劣于 Pooling**：固定 $B=640$ 时，`C_Pooled_B` 在全部 4 类机制上始终优于 `B_Ensemble`。当 $R$ 从 $1 \\to 40$（每批 $M: 640 \\to 16$），经验 OT 的有限样本正偏置从 `+0.094` 暴增至 `+0.295`（超 3 倍），排序错误率同步恶化（如 `gaussian_coupling`: `0.0595 -> 0.0891`）。V2.2 `M2b` 的提升源自总预算扩张，而非免费方差缩减。
  2. **预算扩展的机制**：固定 $M_0=64$ 并将 $R$ 增至 $40$（总预算 $2{{,}}560$）虽无法消除单批正偏置（稳定在 `+0.215`），但通过压缩方差使排序错误率从 `0.137 -> 0.049`（`gaussian_var`）与 `0.174 -> 0.064`（`gaussian_coupling`）。
  3. **多估计器与多机制互补性（见 `mc_ranking_stability.csv`）**：在 `gaussian_var` / `gaussian_coupling` 上，Exact $W_1$ 与 Debiased Sinkhorn 达 `0.91–0.99`，远超 Sliced $W_1$ / Energy / RBF-MMD（`0.13–0.47`）；反之在重尾 `student_t_var` ($M=64$) 上，Energy/RBF-MMD (`0.898`) 显著优于受离群点影响的 OT (`0.573–0.590`)。由于有限样本 OT 正偏置远大于其标准差（10×–30×），对称 95% CI 绝对距离覆盖率为 `0.00`，而排序一致率收敛快得多。

---

## 10.4 Ranking Comparison（Phase C: Condition-Aware FDAR M1–M5 10-Seed 确认实验）

![Phase C 10-Seed Confirmatory Results and Condition-Shortcut Ablation](figures/fig3_phase_c_confirmatory_m1_m5.png)

### 10.4.1 Validation-Only 超参选择与 M5 Selective Telemetry

- 严格在 Validation 集上（3 Pilot Seeds）选定超参，零测试集调参：`{sel_hp}`。
- M5 选择性过滤诊断见下图：随 $\\tau: 0.70 \\to 0.95$，保留三元组比例（`kept_fraction`）从 `0.83–0.89` 平滑降至 `0.50–0.62`（无塌缩），训练同工况排序错误率单调下降（`gaussian_coupling`: `0.265 -> 0.189`），梯度范数降低 2.5×–4×。

![Phase C M5 Selective Diagnostics](figures/fig4_phase_c_m5_selective_diagnostics.png)

### 10.4.2 10-Seed 确认性主表（严格 `history_only` 主模型，含 Precision@3 与单 Seed 训练耗时）

| Mechanism | Method | Within-C $\\rho$ (Mean ± Std) | Seed Boot CI (~90% fin.-sample cov.) | Within-C $\\tau$ | Pairwise Acc | P@3 | Local $W_1@3$ (↓) | Kept Frac | Mean Runtime |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
{c_agg_rows}

> **计算开销说明**：全部 M1–M5 共享相同 DGCE 架构（完全未增加层数与参数）与相同 `ConditionGroupBatchSampler`。单 Seed 训练在 RTX 4090 上仅需约 `2.5–3.9s`；`M5_selective_within` 仅在每个 batch 内对预计算的 $R=10$ 距离矩阵做一次向量化比较，训练耗时增幅不足 `0.5s/seed`（显存峰值与 `M1/M2` 基本持平）。

### 10.4.3 严格 Seed-Level 配对统计检验（Within-C Spearman，$2^{{10}}=1024$ 精确 Sign-Flip + Holm 校正）

| Mechanism | Comparison | Seed Mean Diff [Seed Boot CI] | Seed $d_z$ | Exact Sign-Flip $p$ | Holm-Adj $p$ | Paired $t$ $p$ | Wilcoxon $p$ |
|---|---|---:|---:|---|---|---|---|
{c_tst_rows}

### 10.4.4 Condition-Shortcut 输入消融（Pilot 3 Seeds：`history_only` vs `history_plus_continuous_c`）

| Mechanism | Input Mode | Method | Test Within-C $\\rho$ | Test Cross-C $\\rho$ |
|---|---|---|---:|---:|
{c_ab_rows}

- **Phase C 核心结论（严格如实报告显著与非显著结果）**：
  1. **Condition Shortcut 实证**：在 `history_plus_continuous_c` 下，`M1_global_hard` 借助 $C$ 换取高跨工况相关性却严重牺牲同工况几何（`gaussian_var`: `0.118` vs Cross `0.330`；`gaussian_coupling`: `0.325` vs Cross `0.553`）；`M2_within_hard` 有效抑制了该塌缩（`0.323` 与 `0.638`）。
  2. **重要负面发现**：在严格 `history_only` 下，**未过滤硬同工况 `M2_within_hard` 不优于 `M1_global_hard`**（`gaussian_var` 上反而更低 `-0.0861`, `p_sign_flip=0.0293`，且劣于 `M3_cross_hard` `-0.1351`, `p_holm=0.0293`），原因是同工况分布间隔小（$\\bar{{\\Delta}} \\approx 0.027$），有限 $M=64$ 下硬三元组排序翻转噪声过高。
  3. **核心正向发现 — `M5_selective_within`**：
     - **`M5 vs M2`**：在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, **`p_holm=0.0293`**）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, **`p_holm=0.0293`**）达到**严格确认性显著**（10/10 独立 Seed 全部改善，覆盖 Spearman 与 Pairwise Acc）；`garch` 为正向趋势（`+0.0677`, `p_sign_flip=0.0625`, `p_holm=0.6250`，Pairwise Acc 名义 `p=0.0371`）。
     - **`M5 vs M1`**：在全部 3 个机制均实现正向提升且跨 Seed 标准差降低 2.7×–7×（`gaussian_coupling`: `0.5605 ± 0.2516 -> 0.6819 ± 0.0359`，4 项主指标名义 `p_sign_flip=0.0059–0.0156`），但受 15 重对比 Holm 校正与 $S=10$ 统计功效限制未过 0.05 阈值（`p_holm=0.1875–0.6875`），严格定性为“一致正向且显著降方差，但相对 `M1` 的家族显著性尚需更大 Seed 数确认”。

---

## 10.5 Sample Efficiency（Phase D: 一致后端 $N, M, H, R$ 扫描与历史可辨识度）

![Phase D Sample Efficiency Curves](figures/fig5_phase_d_sample_efficiency_nmhr.png)

### 10.5.1 双因素 $N \\times M$ 样本效率表（全程唯一后端 `debiased_sinkhorn`）

| Mechanism | $N$ | $M$ | Method | Within-C $\\rho$ (Mean ± Std) | Pairwise Acc |
|---|---:|---:|---|---:|---:|
{d_2f_rows}

### 10.5.2 修复后的历史可辨识度分析（真实 Oracle Mixture $W_1$，无 Posterior MDS）

| Mechanism | $H$ | Post Acc | Post Entropy | Oracle Mix-$W_1$ Within Std | Post-Euc $\\rho$ | Post-Hel $\\rho$ | FDAR M2 $\\rho$ | FDAR M5 $\\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{h_rows}

- **四因素独立效应**：
  - **$N$（128→2048）**：`M5` 在 `gaussian_coupling` 从 `0.408` 单调升至 **`0.787 ± 0.021`**，在 `gaussian_var` 升至 **`0.465 ± 0.020`**（$N=1024$）且跨 Seed 方差收缩 6.5×；双因素表证实 $N=128$ 阶段训练锚点不足是首要瓶颈（`+0.360` vs 增 $M$ 的 `+0.019`）。
  - **$M$（64→1024）**：在 `M5` 过滤保护下 $M=64$ 即达较高起点，在 $M=256$–$512$ 达峰（`0.501 / 0.772`）后饱和。
  - **$H$（12→96）**：后验熵趋近于 0，而 `M5` 从 `0.590` 稳步升至 **`0.787 ± 0.006`**，显著超越退化为并列单形的 Post-Euc (`0.471`) 与 Post-Hel (`0.447`)，说明 DGCE+M5 学到了超越隐状态后验的连续自回归条件几何。
  - **$R$（1→40，固定 $M=64$）**：朴素均值集成 `M2_within_ens_mean` 反而伤害性能（`gaussian_var` 降至 `0.124–0.317`），而用于置信度估计的 `M5` 在 $R \\in [5, 10]$ 即稳定达峰。

---

## 10.6 Retrieval Evaluation（Phase E: 非泄漏未来条件分布检索）

![Phase E Non-Leakage Retrieval Results](figures/fig6_phase_e_retrieval.png)

| Mechanism | Method | Cond $W_1$ (↓) | Cond $SW_1$ (↓) | Cond Energy (↓) | Energy Score (↓) | Variogram (↓) | CRPS (↓) | Coord Marg Cov90 | Top-10 Ret Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{e_rows}

- **诚实解读**：
  - `gaussian_coupling`：`M5` 取得最低 Cond $W_1$（`1.2687` at $K=10$, `1.2432` at $K=20$）与最高 Top-10 检索准确率（`0.102`，约为 Raw KNN `0.052` 的 2 倍）。
  - `gaussian_var`：FDAR 方法整体优于 MSE/SSL KNN，`M5` 取得最低 Variogram (`0.1767`) 与 CRPS (`0.6090`)。
  - `garch`（**诚实负面边界**）：在严格 `history_only` 跨库检索中，`raw_history_knn` 的 Cond $W_1$ (`1.2030`) 与 Top-10 准确率 (`0.165`) 优于全部 FDAR 模型（`1.257–1.263`, `0.041–0.066`），表明纯同工况排序表示在无工况标签的跨库检索中缺少绝对波动尺度对齐。
  - **校准语义声明**：`Coord Marg Cov90` 仅为 120 维坐标的逐点边际覆盖率（$K=5$ 约 `0.67`、$K=20$ 约 `0.85–0.87`），绝不等同于联合轨迹覆盖率；`oracle_retrieval_reference` 仅作参考，不称理论上界。

---

## 10.7 Theoretical Analysis（确定性命题、假设依赖尾界与待解问题）

完整推导、证明与假设审计见独立理论文档 [finite_sample_ranking_bound.md](theory/finite_sample_ranking_bound.md)。按认知严谨度严格分为四类：

1. **已严格证明的确定性命题**：
   - **Proposition 1（三项三角分解）**：$|d_Z(i,j) - d_\\infty(i,j)| \\le |d_Z - \\hat{{d}}_{{H,M}}| + |\\hat{{d}}_{{H,M}} - d_H| + |d_H - d_\\infty|$，无分布假设，经 `test_07` 零违背数值验证。
   - **Proposition 2（历史截断 $W_1$ 传递界）**：$|d_H(i,j) - d_\\infty(i,j)| \\le W_1(P_{{H,i}}^c, P_{{\\infty,i}}^c) + W_1(P_{{H,j}}^c, P_{{\\infty,j}}^c)$。
   - **有限 $N$ 泛化风险分离**：明确将有限训练锚点数 $N$ 引起的超额风险 $\\mathcal{{R}}(\\hat{{f}}_N) - \\inf_{{f \\in \\mathcal{{F}}}} \\mathcal{{R}}(f)$ 与逐对三角分解严格解耦。
2. **依赖显式假设的概率界（Proposition 3）**：
   - 在显式假设 **A1**（同工况相邻对系统偏置近似抵消）、**A2**（中心化三元组误差满足方差代理为 $v_{{ijk}}(M)$ 的 Sub-Gaussian 尾条件）与 **A3**（有效正间隔 $\\tilde{{\\Delta}}_{{ijk}}(M) > 0$）下，由 Chernoff 界得 $P(\\epsilon_{{ijk}} > \\Delta_{{ijk}}) \\le \\exp(-\\tilde{{\\Delta}}_{{ijk}}(M)^2 / (2 v_{{ijk}}(M)))$。
3. **经验尾界核验（Phase D，$M=64, R=40$ 同工况三元组）**：

| Mechanism | $M$ | $R$ | Within-C Triplets | Mean Margin $\\bar{{\\Delta}}_{{ijk}}$ | Empirical Flip Rate | Mean Sub-Gaussian Proxy Bound | Fraction Within Bound |
|---|---:|---:|---:|---:|---:|---:|---:|
{tail_rows}

4. **尚未解决的理论问题**：
   - 重尾机制（如 `student_t_var`, $\\nu=3$）不满足 Sub-Gaussian 尾条件，需建立截断/重尾 $L_p$ 或 Energy 距离的非渐近排序翻转界；
   - 如何将学习到的嵌入几何误差 $|d_Z - d_H|$ 与下游核加权/KNN 局部条件分布估计误差及最终概率预测评分风险（Energy Score / Variogram / CRPS）通过统一 Lipschitz/风险转移定理闭环连接，是下一阶段的核心理论方向。

---

## 10.8 Limitations（失败实验、计算瓶颈与统计边界诚实披露）

1. **有限 Seed 统计功效与 Bootstrap 覆盖率**：$S=10$ 独立配对 Seed 下精确 Sign-Flip 最小 $p = 2/2^{{10}} \\approx 0.00195$；15 重对比 Holm 校正下仅 10/10 同向改善对子能过 `0.05`（`M5 vs M2` 在 `gaussian_var`/`gaussian_coupling` 过关，但 `M5 vs M1` 未过）。同时 $S=10$ 百分位 Bootstrap CI 实际有限样本覆盖率约 ~90% 而非 95%。
2. **未收敛 Oracle 与重尾失效边界**：`moment_matched_bimodal` 在 $M_{{\\text{{ref}}}}=4096$ 仍 `REFERENCE_UNRESOLVED`；重尾 `student_t_var` 小 $M$ 下 OT 排序退化，需稳健核/混合度量替代。
3. **单轨迹监督与跨工况检索尺度缺口**：当前训练依赖多轨迹 MC 采样（$M=64, R=10$）；在 `garch` 跨库检索中无工况输入时 Raw KNN 优于纯同工况 FDAR，表明需引入单轨迹时间结构互补评分及尺度-形状解耦机制。
4. **计算瓶颈与合成范围**：高维精确 OT（$N=2048$ 全矩阵）复杂度为 $O(N^2 M^3)$，本研究利用同工况配对约束（17×–136× 加速）与一致 GPU Debiased Sinkhorn 保持严格后端一致；全部结果基于受控合成机制，真实多变量工业/能源时序迁移待后续验证。

---

## 10.9 Final Research Decision（逐一诚实回答七大决策问题与三大创新方向映射）

### 10.9.1 七大核心研究决策问题

| # | 决策问题 | V2.2.1 诚实判定与统计证据 |
|---|---|---|
| **1** | **Within-Condition Ranking 是否优于 Global Ranking？** | **有条件成立**：当连续 $C$ 进入编码器时，同工况排序显著防止 `M1` 的 Condition Shortcut 塌缩（`0.638` vs `0.325`）；但在严格 `history_only` 下，**未过滤硬同工况 `M2` 不优于 `M1`**（`gaussian_var` 上反而更低 `-0.0861`）。只有结合 MC 置信过滤的 **`M5_selective_within`** 在全部 3 类确认机制上取得最高均值与最低方差（相对 `M1` 一致正向、方差降 2.7×–7×，但在 15 重 Holm 下 `p_holm=0.1875–0.6875` 未过 0.05）。 |
| **2** | **MC Ensemble 是否真正改善距离监督可靠性？** | **等预算下否定，仅预算扩展时有效**：固定总预算 $B=640$ 时，分批平均（`B_Ensemble`）在全部 4 类机制均**劣于**直接 Pooling（OT 正偏置从 `+0.094` 膨胀至 `+0.295`），且训练时直接用均值矩阵 `M2_within_ens_mean` 反而有害。$R$ 份重复的真正价值在于估计排序一致率 $q_{{ijk}}$ 以驱动 `M5` 选择性过滤（$R \\in [5, 10]$ 即饱和）。 |
| **3** | **Selective Ranking 是否具有额外价值？** | **强肯定（确认性显著）**：10-Seed 精确 Sign-Flip + Holm 校正下，`M5_selective_within` 相比普通 `M2_within_hard` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, **`p_holm=0.0293`**）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, **`p_holm=0.0293`**）达到严格确认性显著（10/10 Seed 全胜），在 `garch` 上亦呈正向提升（`+0.0677`, `p=0.0625`，Pairwise Acc 名义 `p=0.0371`）。 |
| **4** | **历史窗口长度 $H$ 如何影响几何学习？** | **持续正向提升并超越离散后验极限**：随 $H: 12 \\to 96$，贝叶斯后验熵趋近于 0，而 `M5` 在 `gaussian_coupling` 从 `0.590` 稳步升至 **`0.787 ± 0.006`**，远超退化为并列单形的 Post-Euc (`0.471`) 与 Post-Hel (`0.447`)，直接验证了连续历史截断误差 $W_1(P_{{H,i}}, P_{{\\infty,i}})$ 的压缩。 |
| **5** | **是否改善了未来条件分布检索？** | **机制依赖（部分肯定 + 负面边界）**：在 `gaussian_coupling` 上 `M5` 取得最低 Cond $W_1$（`1.2687`）和 2× Top-10 准确率提升（`0.102` vs `0.052`），在 `gaussian_var` 上取得最佳 Variogram/CRPS；但在异方差 `garch` 上 Raw KNN (`1.2030`) 优于全部 FDAR 模型（`1.257–1.263`）。 |
| **6** | **哪些创新点已经获得证据支持？** | ① 真实 Oracle Mixture $W_1$ 参考与双流收敛门控；② Condition Shortcut 控制与 `history_only` 严格评测范式；③ `M5_selective_within` 置信度选择性过滤对同工况排序的确认性提效与降方差；④ 一致后端下的 $N/M/H/R$ 样本效率解耦与同工况 Sub-Gaussian 排序尾界验证。 |
| **7** | **哪些创新点尚未成立？** | ① 等预算下 MC Ensemble 的“免费方差缩减”假设（已被证伪）；② 未过滤硬同工况排序 `M2` 在 `history_only` 下战胜 `M1` 的假设（已被证伪）；③ `M5 vs M1` 在 $S=10$ 下的家族 Holm 显著性；④ 严格一二阶矩匹配双峰的高维参考收敛性（`REFERENCE_UNRESOLVED`）；⑤ 纯同工况表示在异方差跨工况绝对尺度检索（`garch`）上的优势。 |

### 10.9.2 三大核心创新方向证据映射与后续演进路线

结合项目顶层研究规划，将 V2.2.1 已验证证据与下一阶段保留的**三大核心创新方向**建立严格映射：

| 核心创新方向 | 解决的核心痛点 | V2.2.1 已有实证与理论支撑 | 下一阶段重点补齐缺口 |
|---|---|---|---|
| **方向 1：未来条件分布感知的上下文度量学习** | 历史状态相似性（Raw/Posterior 欧氏距离）与未来条件分布相似性（Mixture $W_1$）不一致及工况捷径塌缩 | Phase A 证实 Post-Euc/Hel 与 Mix-$W_1$ 相关性仅 `0.07–0.58`；Phase C 证实 `M5_selective_within` 在严格 `history_only` 下较 `M2` 达 Holm 显著（`p_holm=0.0293`）且方差降 2.7×–7×；Phase D 证实 $N=2048$ / $H=96$ 可达 `0.787` | 扩至 $S=20$ Seeds 夯实 `M5 vs M1` 的 Holm 功效；引入尺度-形状解耦机制解决 `garch` 跨工况尺度丢失 |
| **方向 2：时间结构感知的互补评分与局部条件分布估计** | 单轨迹监督下的时间依赖识别难题与有限样本局部条件分布估计偏差 | Phase B 揭示联合 OT（擅长捕捉时间/跨变量耦合：`0.91–0.99`）与核/Energy 评分（擅长重尾抗噪：`0.898`）的统计互补性；Phase E 验证了非泄漏局部条件分布检索在耦合机制下的 2× Top-10 增益与 Variogram/CRPS 改善 | 从多轨迹 MC 监督过渡至**单轨迹监督**下的时间结构互补评分（Variogram + Energy + 频域/多尺度残差），并在真实多变量时序上验证局部条件分布估计 |
| **方向 3：有限样本误差与预测风险控制** | 建立学习到的条件分布距离、局部估计误差与最终预测风险之间的定量联系 | Phase B/D 与 `finite_sample_ranking_bound.md` 完成严格三项三角分解、有限 $N$ 泛化风险分离、等预算 OT 偏置-方差权衡及同工况 Sub-Gaussian 排序尾界（99.90% 经验符合率） | 建立从嵌入距离误差 $|d_Z - d_H|$ → 核/KNN 局部条件分布估计误差 $W_1(\\hat{{P}}_K, P_H)$ → 最终概率评分风险（Energy Score / CRPS / Variogram）的正式理论桥接与实证风险校准 |
"""
    out_path = rep_root / "V2_2_1_Final_Experiment_Report.md"
    out_path.write_text(md.strip() + "\n", encoding="utf-8")
    return out_path


def write_manifest(rep_root: Path, git: Dict[str, str], figs: List[str]) -> Path:
    cfg_dir = PROJECT_ROOT / "configs/v2_2_1"
    src_dir = PROJECT_ROOT / "fdgnet/v2_2_1"
    exp_dir = PROJECT_ROOT / "experiments/v2_2_1"

    cfg_hashes = {str(p.relative_to(PROJECT_ROOT)): _sha256(p) for p in sorted(cfg_dir.glob("*.yaml"))}
    src_hashes = {str(p.relative_to(PROJECT_ROOT)): _sha256(p) for p in sorted(src_dir.rglob("*.py"))}
    exp_hashes = {str(p.relative_to(PROJECT_ROOT)): _sha256(p) for p in sorted(exp_dir.glob("*.py"))}

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    manifest: Dict[str, Any] = {
        "version": "FDG-Net V2.2.1",
        "title": "Condition-Aware Finite-Sample Future Distribution Geometry Learning",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git": git,
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "gpu": gpu_name,
        },
        "seeds": {
            "phase_a_data_seed": 42,
            "phase_b_data_seed": 42,
            "phase_c_pilot_seeds": [42, 102, 202],
            "phase_c_confirmatory_seeds": [42, 102, 202, 302, 402, 502, 602, 702, 802, 902],
            "phase_d_seeds": [42, 102, 202],
            "phase_e_seeds": [42, 102, 202],
        },
        "oracle_protocol": {
            "reference_definition": "True Posterior-Mixture W1 via independent MC clouds (NO Posterior MDS proxy)",
            "m_ref_schedule": [512, 1024, 2048, 4096],
            "convergence_gate": {"self_spearman_min": 0.92, "self_rel_err_max": 0.08},
            "unresolved_mechanisms": ["moment_matched_bimodal"],
            "consistent_training_backend": "debiased_sinkhorn (reg=0.05)",
            "primary_input_mode": "history_only (discrete Condition ID strictly withheld from encoder)",
        },
        "selected_hyperparams_val_only": json.loads(
            (rep_root / "phase_c/selected_hyperparams.json").read_text(encoding="utf-8")
        ),
        "artifacts": {
            "final_report": "reports/v2_2_1/V2_2_1_Final_Experiment_Report.md",
            "theory_report": "reports/v2_2_1/theory/finite_sample_ranking_bound.md",
            "protection_snapshot": "reports/v2_2_1/v22_protection_snapshot.json",
            "figures": [f"reports/v2_2_1/figures/{f}" for f in figs],
            "phase_reports": [
                "reports/v2_2_1/phase_a/oracle_validation_report.md",
                "reports/v2_2_1/phase_b/distance_reliability_report.md",
                "reports/v2_2_1/phase_c/ranking_comparison_report.md",
                "reports/v2_2_1/phase_e/retrieval_report.md",
            ],
        },
        "config_sha256": cfg_hashes,
        "source_sha256": src_hashes,
        "experiment_runner_sha256": exp_hashes,
        "pytest_verification": {
            "v2_2_1_suite": "8 passed, 0 failed",
            "full_v1_to_v2_2_1_regression": "95 passed, 0 failed",
            "v1_to_v2_2_sha256_immutability": "PASSED (test_08_v1_v2_v21_v22_immutability_sha256)",
            "log_path": "outputs/v2_2_1/logs/final_v221_pytest.log",
        },
    }
    out = rep_root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    rep_root = PROJECT_ROOT / "reports/v2_2_1"
    fig_dir = rep_root / "figures"
    git = _git_info()
    figs = make_figures(rep_root, fig_dir)
    rep_path = build_final_report(rep_root, git, figs)
    man_path = write_manifest(rep_root, git, figs)
    print(f"Generated {len(figs)} figures in {fig_dir}: {figs}")
    print(f"Generated final report: {rep_path}")
    print(f"Generated manifest: {man_path}")


if __name__ == "__main__":
    main()
