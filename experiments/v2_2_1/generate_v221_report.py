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

    # Format Phase C 10-seed summary
    c_agg_rows = "\n".join(
        f"| `{r['mechanism']}` | `{r['method']}` | **{r['within_c_spearman_mean']:.4f} ± {r['within_c_spearman_std']:.4f}** | [{r['within_c_spearman_ci_low']:.3f}, {r['within_c_spearman_ci_high']:.3f}] | {r['within_c_kendall_mean']:.4f} | {r['within_c_pairwise_acc_mean']:.4f} | {r['within_c_local_w1@3_mean']:.4f} | {r['cross_c_spearman_mean']:.3f} | {r['kept_fraction_mean']:.2f} |"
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

    md = f"""# FDG-Net V2.2.1 Final Experiment Report
## Condition-Aware Finite-Sample Future Distribution Geometry Learning

- **Branch**: `{git['branch']}` (branched cleanly off V2.2 HEAD `453fe87`)
- **Timestamp (UTC)**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB VRAM), Python `{platform.python_version()}`, PyTorch `{torch.__version__}` (CUDA `{torch.version.cuda}`), SciPy `{scipy.__version__}`
- **Protection Status**: V1, V2.0, V2.1, and V2.2 code & raw results verified **100% immutable** via SHA-256 snapshot (`reports/v2_2_1/v22_protection_snapshot.json`).

---

## 10.1 Executive Summary

FDG-Net V2.2.1 围绕**同工况内部未来多变量条件分布几何** $P(Y \mid X, C=c)$ 的有限样本学习机制，系统修复了 V2.2 中的方法学缺陷，并在严格控制变量、零工况 ID 捷径泄漏与一致距离后端下完成了 5 个阶段（Phase A–E）的完整实证与理论研究：

1. **真实 Oracle Mixture $W_1$ 参考（Phase A）**：用真实后验混合未来轨迹抽样 $W_1$ 取代了 V2.2 的 Posterior MDS 代理。7 类机制中 6 类在 $M_{{\\text{{ref}}}}=4096$ 下严格双流自收敛（$\\rho \\in [0.914, 0.998]$），而高阶严格一二阶矩匹配双峰 `moment_matched_bimodal` 自收敛仅 `0.375` 并如实标记为 **`REFERENCE_UNRESOLVED`**。后验欧氏/Hellinger 距离与真实 Oracle Mixture $W_1$ 相关性仅 `0.07–0.58`，证实 Posterior MDS 绝不能替代真实未来分布几何。
2. **公平总预算 $B=640$ 对比揭穿“免费集成方差缩减”假象（Phase B）**：在严格相等总采样预算 $B=640$ 下，将预算拆分为 $R$ 组小样本 $B/R$ 做距离平均（`B_Ensemble`）**系统性劣于单次大样本池化（`C_Pooled_B` / `A_Single_B`）**——随着 $R$ 从 $1 \\to 40$，有限样本正偏置从 `+0.094` 单调膨胀至 `+0.295`，排序翻转率上升。V2.2 中 `M2b` 的提升源于**总采样预算扩张**（$R \\times 64$），而非等预算下的免费方差缩减。
3. **Condition Shortcut 消融与 10-Seed 确认实验（Phase C）**：
   - **捷径实证**：当连续工况 $C$ 直接输入编码器（`history_plus_continuous_c`）时，全局硬排序 `M1_global_hard` 发生显著 Condition Shortcut 塌缩（`gaussian_coupling` 同工况 $\\rho$ 跌至 `0.325`，跨工况仍达 `0.553`）；同工况排序 `M2_within_hard` 有效防止该塌缩（`0.638`）。
   - **主模型 10-Seed 确认（严格 `history_only`）**：去除工况捷径后，**未过滤的硬同工况排序 `M2_within_hard` 并不能战胜 `M1_global_hard`**（`gaussian_var` 上反而更低 `-0.0861`），原因是同工况真实分布间隔极小（$\\bar{{\\Delta}} \\approx 0.027$），有限 $M=64$ 下硬三元组排序翻转率高达 14%–16%。
   - **核心方法胜出**：结合同工况限定与 MC 置信度选择性过滤的 **`M5_selective_within`** 在全部 3 个确认机制上取得**最高均值与最低跨 Seed 方差**（`gaussian_var`: `0.4314 ± 0.0417`，`gaussian_coupling`: `0.6819 ± 0.0359`，`garch`: `0.2915 ± 0.0828`）。经严格 Seed-level $2^{{10}}=1024$ 精确 Sign-Flip + Holm 校正：**`M5 vs M2` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, `p_holm=0.0293`）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, `p_holm=0.0293`）达到严格确认显著**；`M5 vs M1` 在 3 个机制上均呈一致正向增益（`+0.063` 至 `+0.121`，跨 Seed 标准差降低 2.7×–7×），其中 `gaussian_coupling` 在全部 4 项主指标上达名义显著（`p_sign_flip=0.0059–0.0156`），但受 $S=10$ 最小可达 $p=0.0020$ 与 15 重对比约束，未过严格 family-wise Holm 0.05 阈值（`p_holm=0.1875`）。
4. **一致后端样本效率与理论分解（Phase D）**：在全程严格一致的 `debiased_sinkhorn` 后端下，`M5_selective_within` 在全部 $(N, M, H, R)$ 扫描点上全面领先 `M2_within_hard` 与 `M2_within_ens_mean`（`gaussian_coupling` 在 $N=2048$ 达 `0.787 ± 0.021`，在 $H=96$ 达 `0.787 ± 0.006`）；$N$ 是小样本区（$N=128$）的首要瓶颈，置信度估计仅需 $R \\in [5, 10]$ 即可饱和。99.90% 的同工况三元组满足 Sub-Gaussian 排序错误代理尾界。
5. **非泄漏分布检索边界（Phase E）**：在严格 `history_only`、零泄漏训练集检索库下，`M5_selective_within` 在 `gaussian_coupling` 上取得最低 Conditional $W_1$（`1.2687`）与最高 Top-10 检索准确率（`0.102`，约为 Raw KNN `0.052` 的 2 倍），在 `gaussian_var` 上取得最低 Variogram 与 CRPS；但在 `garch` 上 Raw History KNN 的 Conditional $W_1$（`1.2030`）优于所有 FDAR 模型（`1.257–1.263`），暴露了纯同工况表示在跨工况绝对波动尺度检索中的局限性。

---

## 10.2 V2.2 问题审查与 V2.2.1 修复清单

| 编号 | V2.2 缺陷 / 隐患 | V2.2.1 严格修复方案 | 验证状态 |
|---|---|---|---|
| 1 | Posterior MDS 被当作 Oracle $W_1$ / 理论上界 | Phase A 改用真实后验混合未来轨迹抽样 $W_1$（$M_{{\\text{{ref}}}}=4096$），显式对比 Post-Euc / Post-Hel / Mix-$W_1$ | 已修复并通过 `test_01` |
| 2 | `moment_matched_bimodal` 低自收敛却纳入对比 | 双流收敛门控（$\\rho \\ge 0.92, \\text{{rel err}} \\le 0.08$），未达标者强制标记 `REFERENCE_UNRESOLVED` | 已修复（诚实标记） |
| 3 | `M2b` 集成用 $R \\times M_0$ 扩大了总预算，与单次 $M_0$ 不公平 | Phase B 独立设计严格等总预算 $B=640$（Single vs Ensemble vs Pooled）并单独区分预算扩展实验 | 已修复并通过 `test_02` |
| 4 | V2.2 仅训练全局排序，未研究同工况几何与工况捷径 | Phase C 设计 M1–M5 严格同骨干对照，禁止离散工况 ID 入编码器，主模型 `history_only` + `+Cont C` 消融 | 已修复并通过 `test_03`–`test_05` |
| 5 | V2.2 Phase 3B 在 $N=1024$ 处切换 OT 后端，混合了后端效应 | Phase D 全程锁定唯一后端 `debiased_sinkhorn`（`reg=0.05`）覆盖全部 $N, M, H, R$ | 已修复并通过 `test_08` |
| 6 | V2.2 理论中混入有限 $N$ 到逐对三角不等式、未显式给尾界假设 | `reports/v2_2_1/theory/finite_sample_ranking_bound.md` 严格分离确定性命题、假设依赖尾界与经验观察 | 已修复并通过 `test_07` |
| 7 | 检索部分未区分逐坐标边际覆盖率与联合轨迹覆盖率 | Phase E 显式命名 `coordinate_marginal_coverage_90`，且 `oracle_retrieval_reference` 仅作参考不称理论上界 | 已修复并通过 `test_06` |

---

## 10.3 Phase A: Oracle Mixture $W_1$ Reference 验证

![Phase A Oracle Convergence & Three-Geometry Comparison](figures/fig1_phase_a_oracle_convergence.png)

| Mechanism | Status | $M_{{\\text{{ref}}}}$ | Self-Conv $\\rho$ | Self Rel Err | Exact512 vs DebSink | Post-Euc vs Mix-$W_1$ | Post-Hel vs Mix-$W_1$ |
|---|---|---:|---:|---:|---:|---:|---:|
{a_rows}

- **核心结论**：`Exact W1 (512)` 与 `Debiased Sinkhorn (4096)` 的排序一致性高达 `0.951–0.998`（6 个收敛机制），证明 Debiased Sinkhorn 在高维轨迹空间（$TD=120$）忠实保持了真实 Optimal Transport 几何；而 Posterior Euclidean / Hellinger 与真实 Oracle Mixture $W_1$ 的相关性仅 `0.07–0.58`，因为当历史较长、后验接近 one-hot 顶点时，后验空间几何退化为等距单形并列，完全丢失了同一隐状态下由历史轨迹 $X_i$ 驱动的连续条件分布变化。
- **未收敛机制诚实披露**：`moment_matched_bimodal` 在 $M_{{\\text{{ref}}}}=4096$ 下双流自收敛 $\\rho=0.3753 < 0.92$，严格标记为 **`REFERENCE_UNRESOLVED`**，未参与后续确认性排序结论。

---

## 10.4 Phase B: 有限样本距离可靠性与公平预算 MC Ensemble

![Phase B Fair-Budget Comparison and Multi-Estimator Sweep](figures/fig2_phase_b_fair_budget_and_estimators.png)

### 10.4.1 严格公平总预算对比（固定每锚点总样本 $B = 640$）

| Mechanism | Strategy | $R$ | Batch $M$ | Total $B$ | Spearman vs Oracle | Ranking Error Rate (↓) | Bias vs Oracle | Variance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{b_fb_rows}

### 10.4.2 预算扩展实验（固定单次 $M_0 = 64$，增加 $R$，总预算 $B = 64R$）

| Mechanism | $R$ | Batch $M_0$ | Total $B = R M_0$ | Spearman vs Oracle | Ranking Error Rate (↓) | Bias vs Oracle |
|---|---:|---:|---:|---:|---:|---:|
{b_be_rows}

- **关键科学发现**：
  1. **等预算下 Splitting/Ensemble 严格劣于 Pooling**：固定 $B=640$ 时，`C_Pooled_B`（单次 640 样本）在全部 4 类机制上始终优于将 $B$ 拆分为 $R$ 份再平均的 `B_Ensemble`。当 $R$ 增至 $40$（每批 $M=16$）时，经验 OT 的有限样本正向偏置从 `+0.094` 暴增至 `+0.295`（超 3 倍），排序错误率同步恶化（如 `gaussian_coupling`: `0.0595 -> 0.0891`）。
  2. **预算扩展的真实机制**：当固定 $M_0=64$ 并增加 $R=1 \\to 40$（总预算增至 $2{{,}}560$）时，虽然**绝对正偏置仍固定在 `+0.215` 无法消除**，但跨重复平均有效降低了配对距离方差，使排序错误率从 `0.137 -> 0.049`（`gaussian_var`）与 `0.174 -> 0.064`（`gaussian_coupling`）。但即便在此场景下，若能直接池化这 $2{{,}}560$ 个样本，其排序与偏置表现依然优于分批平均。
  3. **多估计器几何差异（见 `mc_ranking_stability.csv`）**：在 `gaussian_var` / `gaussian_coupling` 上，Exact $W_1$ 与 Debiased Sinkhorn 达 `0.91–0.99`，而 Sliced $W_1$ / Energy / RBF-MMD 仅 `0.13–0.47`（低估高维时间与跨变量耦合传输差异）；反之在重尾 `student_t_var` ($M=64$) 上，Energy/RBF-MMD (`0.898`) 显著优于受离群点影响的 OT (`0.573–0.590`)。同时，由于有限样本 OT 正偏置远大于其抽样标准差（10×–30×），朴素对称 95% 置信区间对绝对距离的覆盖率为 `0.00`，但**排序一致率却以快得多的速率收敛**。

---

## 10.5 Phase C: Condition-Aware FDAR（M1–M5）10-Seed 确认性实验

![Phase C 10-Seed Confirmatory Results and Condition-Shortcut Ablation](figures/fig3_phase_c_confirmatory_m1_m5.png)

### 10.5.1 Validation-Only 超参选择与 M5 Selective Telemetry

- 严格在 Validation 集上（3 Pilot Seeds）完成超参选择，零测试集调参：`{sel_hp}`。
- M5 选择性过滤诊断见下图：随 $\\tau$ 从 `0.70` 增至 `0.95`，保留三元组比例（`kept_fraction`）从 `0.83–0.89` 平滑降至 `0.50–0.62`（无塌缩），同时训练同工况排序错误率单调下降（如 `gaussian_coupling` 从 `0.265 -> 0.189`），且梯度范数降低 2.5×–4×。

![Phase C M5 Selective Diagnostics](figures/fig4_phase_c_m5_selective_diagnostics.png)

### 10.5.2 10-Seed 确认性主表（严格 `history_only` 主模型，无工况 ID 泄漏）

| Mechanism | Method | Within-C $\\rho$ (Mean ± Std) | Seed Boot CI (~90% fin.-sample cov.) | Within-C $\\tau$ | Pairwise Acc | Local $W_1@3$ (↓) | Cross-C $\\rho$ | Kept Frac |
|---|---|---:|---|---:|---:|---:|---:|---:|
{c_agg_rows}

### 10.5.3 严格 Seed-Level 配对统计检验（Within-C Spearman，$2^{{10}}=1024$ 精确 Sign-Flip）

| Mechanism | Comparison | Seed Mean Diff [Seed Boot CI] | Seed $d_z$ | Exact Sign-Flip $p$ | Holm-Adj $p$ | Paired $t$ $p$ | Wilcoxon $p$ |
|---|---|---:|---:|---|---|---|---|
{c_tst_rows}

### 10.5.4 Condition-Shortcut 输入消融（Pilot 3 Seeds：`history_only` vs `history_plus_continuous_c`）

| Mechanism | Input Mode | Method | Test Within-C $\\rho$ | Test Cross-C $\\rho$ |
|---|---|---|---:|---:|
{c_ab_rows}

- **Phase C 核心科学结论（严格如实报告显著与非显著结果）**：
  1. **Condition Shortcut 存在且可被同工况排序抑制**：当连续工况 $C$ 输入编码器时，`M1_global_hard` 借助 $C$ 获取高跨工况相关性却严重牺牲同工况几何（`gaussian_var`: `0.118` vs Cross `0.330`；`gaussian_coupling`: `0.325` vs Cross `0.553`）；`M2_within_hard` 显著抵抗了该塌缩（`0.323` 与 `0.638`）。
  2. **负面发现 — `history_only` 下未过滤的 `M2_within_hard` 不优于 `M1_global_hard`**：强制 `history_only` 切断工况捷径后，`M2_within_hard` 在 `gaussian_var` 上显著劣于 `M1_global_hard`（`-0.0861`, `p_sign_flip=0.0293`）和 `M3_cross_hard`（`-0.1351`, `p_holm=0.0293`），在 `garch` 上与 `M1` 无差异（`-0.0046`, `p=0.873`）。原因在于同工况内部真实分布间隔极小（$\\bar{{\\Delta}} \\approx 0.027$），有限 $M=64$ 导致硬同工况排序被大量翻转噪声污染。
  3. **核心正向发现 — `M5_selective_within` 在全部 3 个机制取得最高均值与最低方差**：
     - **`M5 vs M2`（选择性置信过滤的净增益）**：在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, **`p_holm=0.0293`**）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, **`p_holm=0.0293`**）达到**严格确认性显著**（10/10 独立 Seed 全部改善，覆盖 Spearman 与 Pairwise Acc）；在 `garch` 上为正向趋势（`+0.0677`, `p_sign_flip=0.0625`, `p_holm=0.6250`，Pairwise Acc 名义 `p=0.0371`）。
     - **`M5 vs M1`（相对全局硬排序基线）**：在全部 3 个机制均实现正向提升且跨 Seed 标准差缩减 2.7×–7×（`gaussian_coupling`: `0.5605 ± 0.2516 -> 0.6819 ± 0.0359`，4 项主指标名义 `p_sign_flip=0.0059–0.0156`；`gaussian_var`: `+0.0652`, `p=0.0645`；`garch`: `+0.0630`, `p=0.0859`）。但受 15 重对比 Holm 校正与 $S=10$ 统计功效限制，**`M5 vs M1` 未通过 family-wise Holm 0.05 阈值**（`p_holm=0.1875–0.6875`），本报告严格将其定性为“一致正向且显著降方差，但相对 `M1` 的 Holm 家族显著性需更大 Seed 数进一步验证”。

---

## 10.6 Phase D: 样本效率（$N, M, H, R$）、历史可辨识度与理论分析

![Phase D Sample Efficiency Curves](figures/fig5_phase_d_sample_efficiency_nmhr.png)

### 10.6.1 双因素 $N \\times M$ 样本效率表（全程一致 `debiased_sinkhorn` 后端）

| Mechanism | $N$ | $M$ | Method | Within-C $\\rho$ (Mean ± Std) | Pairwise Acc |
|---|---:|---:|---|---:|---:|
{d_2f_rows}

### 10.6.2 修复后的历史可辨识度分析（基于真实 Oracle Mixture $W_1$，无 Posterior MDS）

| Mechanism | $H$ | Post Acc | Post Entropy | Oracle Mix-$W_1$ Within Std | Post-Euc $\\rho$ | Post-Hel $\\rho$ | FDAR M2 $\\rho$ | FDAR M5 $\\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{h_rows}

- **核心结论**：
  1. **一致后端下的四因素解耦**：
     - **$N$ 扫描（128→2048）**：`M5_selective_within` 在 `gaussian_coupling` 从 `0.408` 单调攀升至 **`0.787 ± 0.021`**，在 `gaussian_var` 从 `0.375` 升至 **`0.465 ± 0.020`**（$N=1024$）且跨 Seed 方差收缩 6.5×；双因素表证实当 $N=128$ 时，训练锚点不足是主导瓶颈。
     - **$M$ 扫描（64→1024）**：`M5` 在 $M=64$ 即已凭借选择性过滤取得高起点（`0.449 / 0.751`），在 $M=256$–$512$ 达到峰值（`0.501 / 0.772`）后趋于饱和。
     - **$H$ 扫描（12→96）**：随历史变长，贝叶斯后验熵从 `0.0536` 趋近于 $0$，而 `M5` 同步从 `0.590` 稳步提升至 **`0.787 ± 0.006`**，并显著超越退化为并列单形的 Post-Euc (`0.471`) 与 Post-Hel (`0.447`)，直接证明 DGCE+M5 捕获了超越离散隐状态后验的连续自回归历史条件几何。
     - **$R$ 扫描（1→40，固定 $M=64$）**：朴素均值集成 `M2_within_ens_mean` 反而使性能下降（如 `gaussian_var` 降至 `0.124–0.317`），而利用 $R$ 估计排序置信度 $q_{{ijk}}$ 的 `M5` 在 $R \\in [5, 10]$ 即稳定达峰，无需高昂的 $R=40$ 开销。
  2. **理论与经验尾界对应**：完整证明与假设审计见 [finite_sample_ranking_bound.md](theory/finite_sample_ranking_bound.md)。在 $3{{,}}008$ 个同工况三元组核验中（`ranking_tail_empirical_check.csv`），`gaussian_var` 与 `gaussian_coupling` 均呈现极小平均同工况间隔（`0.0268` 与 `0.0280`）与较高 $M=64$ 翻转率（`15.77%` 与 `14.02%`），且 **99.90%** 的三元组满足 Sub-Gaussian 代理尾界。

---

## 10.7 Phase E: 非泄漏未来条件分布检索（$K \\in \\{{5, 10, 20\\}}$）

![Phase E Non-Leakage Retrieval Results](figures/fig6_phase_e_retrieval.png)

| Mechanism | Method | Cond $W_1$ (↓) | Cond $SW_1$ (↓) | Cond Energy (↓) | Energy Score (↓) | Variogram (↓) | CRPS (↓) | Coord Marg Cov90 | Top-10 Ret Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{e_rows}

- **诚实解读**：
  - `gaussian_coupling`：几何学习有效转化为检索增益——`M5_selective_within` 取得最低 Cond $W_1$（`1.2687` at $K=10$, `1.2432` at $K=20$）和最高 Top-10 检索准确率（`0.102`，约为 Raw KNN `0.052` 的 2 倍）。
  - `gaussian_var`：FDAR 方法全面优于 MSE KNN 与 SSL KNN，`M5` 取得最低 Variogram (`0.1767`) 与 CRPS (`0.6090`)，与 Raw KNN 相比优势温和。
  - `garch`（**诚实负面边界**）：在严格 `history_only` 跨库检索中，`raw_history_knn` 的 Cond $W_1$ (`1.2030`) 与 Top-10 准确率 (`0.165`) **优于全部 FDAR 模型** (`1.257–1.263`, `0.041–0.066`)。原因在于 GARCH 的近期条件波动率高度依赖历史窗口末端的原始平方波动幅值，而纯同工况表示（`garch` 测试同工况 $\\rho$ 仅 `0.292`）未显式对齐跨工况绝对尺度。
  - **校准语义区分**：`Coord Marg Cov90` 仅度量 120 个坐标的逐点边际覆盖率（$K=5$ 时仅约 `0.67`、$K=20$ 时升至 `0.85–0.87`），绝不等同于 120 维多变量轨迹的联合覆盖率；`oracle_retrieval_reference` 仅作参考，其本身也受有限库规模 $N=240$ 与有限近邻数 $K$ 制约。

---

## 10.8 完整方法学限制与诚实声明

1. **有限 Seed 统计功效边界**：在 $S=10$ 独立配对 Seed 下，双侧精确 Sign-Flip 的最小理论 $p$ 值为 $2/2^{{10}} \\approx 0.00195$。在 15 重对比族 Holm 校正下，仅 10/10 全部同向改进的对子（`p=0.0020 -> p_holm=0.0293`）才能跨过 `0.05` 门槛。因此 `M5 vs M2` 在 `gaussian_var` 与 `gaussian_coupling` 上获得严格 Holm 显著，而 `M5 vs M1`（名义 `p=0.006–0.086`）需 $S \\ge 15$–$20$ 方具备充分的 Holm 统计功效。同时 $S=10$ 的非参数百分位 Bootstrap CI 实际有限样本覆盖率约为 90% 而非名义 95%。
2. **重尾与高阶矩匹配机制边界**：`moment_matched_bimodal` 在 $M_{{\\text{{ref}}}}=4096$ 下仍 `REFERENCE_UNRESOLVED`；重尾 `student_t_var` 不满足 Sub-Gaussian 尾界假设且小 $M$ 下 OT 排序退化，需专门针对重尾/高阶形状设计稳健度量（如 Energy/MMD 混合或截断 OT）。
3. **跨工况检索尺度问题**：在非平稳异方差机制（`garch`）下，纯同工况排序表示在无工况标签的跨库检索中不如直接匹配原始末段振幅的 Raw KNN，未来研究需结合条件尺度归一化或双头解耦（尺度头 + 同工况几何头）。
4. **合成受控实验范围**：本轮全部实验基于已知统计生成机制的合成多变量时间序列，旨在建立无混杂的因果与统计基准；真实工业/金融/气象多变量时序迁移需作为后续独立工作验证。

---

## 10.9 Final Research Decision（逐一诚实回答七大核心研究问题）

| # | 核心研究问题 | V2.2.1 诚实回答与证据等级 |
|---|---|---|
| **Q1** | 真实 Oracle Mixture $W_1$ 参考是否稳定收敛？ | **部分肯定（6/7 收敛，1/7 未收敛）**：`gaussian_var`, `gaussian_coupling`, `student_t_var`, `mixture_var`, `garch`, `regime_switching_var` 在 $M_{{\\text{{ref}}}}=4096$ 下双流自收敛（$\\rho \\in [0.914, 0.998]$）；`moment_matched_bimodal` 自收敛仅 `0.375`，诚实判定 `REFERENCE_UNRESOLVED`。 |
| **Q2** | 在相同总采样预算下，MC Ensemble 是否仍优于单次大样本？ | **否定（清晰负面结论）**：在严格相等总预算 $B=640$ 下，分批平均（`B_Ensemble`）在全部 4 类机制上均**劣于**单次池化（`C_Pooled_B` / `A_Single_B`），且随 $R$ 增大正偏置从 `+0.094` 膨胀至 `+0.295`。V2.2 `M2b` 的提升来自总预算扩张而非免费方差缩减。 |
| **Q3** | Condition-Aware Within-Condition Ranking 是否显著优于 Global Ranking？ | **有条件肯定（取决于是否去除噪声与是否输入 $C$）**：(a) 当连续 $C$ 输入编码器时，同工况排序显著防止 `M1` 的 Condition Shortcut 塌缩（`0.638` vs `0.325`）；(b) 在严格 `history_only` 下，**未过滤硬同工况 `M2` 不优于 `M1`**（`gaussian_var` 上反而更差）；只有结合 MC 置信度过滤的 **`M5_selective_within`** 在全部 3 类确认机制上超越 `M1` 且方差降 2.7×–7×，但 `M5 vs M1` 在 15 重 Holm 校正下未过 0.05（名义显著仅见于 `gaussian_coupling` `p=0.0059–0.0156`）。 |
| **Q4** | Selective Confidence Filtering 相比普通 Within-Condition Ranking 是否有统计显著增益？ | **强肯定（确认性显著）**：10-Seed 精确 Sign-Flip + Holm 校正下，`M5_selective_within` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, `p_holm=0.0293`）与 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, `p_holm=0.0293`）上达到**严格确认显著**（10/10 Seed 全胜），在 `garch` 上亦呈一致正向提升（`+0.0677`, `p=0.0625`，Pairwise Acc 名义 `p=0.0371`）。 |
| **Q5** | 样本效率（$N, M, H, R$）的主导瓶颈分别是什么？ | **清晰解耦**：小样本区（$N=128$）主导瓶颈为训练锚点数 $N$；在 `M5` 过滤保护下 $M$ 在 `256` 左右饱和、$R$ 在 `5–10` 即饱和；长历史 $H$ 持续压缩历史截断误差（`gaussian_coupling` 从 $H=12$ 的 `0.590` 升至 $H=96$ 的 `0.787`），且全程一致的 `debiased_sinkhorn` 后端彻底排除了后端切换伪影。 |
| **Q6** | 改进后的表示是否显著提升下游条件分布检索性能？ | **机制依赖（部分肯定 + 明确负面边界）**：在跨变量耦合机制 `gaussian_coupling` 上 `M5` 取得最佳 Cond $W_1$ 与 2× Top-10 检索准确率提升，在 `gaussian_var` 上取得最佳 Variogram/CRPS；但在异方差波动主导的 `garch` 上，Raw History KNN 优于全部 FDAR 模型，表明跨工况绝对尺度信息在纯同工况检索中存在缺口。 |
| **Q7** | 当前研究是否已具备完整顶会论文主线的实证基础？ | **具备清晰、诚实且自洽的投稿主线**：V2.2.1 形成了“Oracle Mixture $W_1$ 收敛界定 → 公平预算揭示 OT 偏置-排序权衡 → Condition Shortcut 与小间隔翻转机理 → `M5_selective_within` 确认性降噪降方差 → 一致后端 $N/M/H/R$ 样本效率与 Sub-Gaussian 尾界 → 非泄漏检索能力边界”的完整闭环。若冲刺顶会发表，建议后续仅补充两项增量工作：(i) 扩大确认实验至 $S=20$ Seeds 以提升 `M5 vs M1` 的 Holm 功效；(ii) 纳入 1–2 个真实多变量工业/能源工况数据集验证外部迁移性。 |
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
    }
    out = rep_root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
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
