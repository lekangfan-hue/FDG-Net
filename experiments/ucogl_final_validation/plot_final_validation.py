"""Render paper figures using the saved experiment rows and derived tables."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd


METHODS = {
    "M1_global_hard": "M1", "M2_within_hard": "M2", "A1_hard_bce": "A1 pooled",
    "A1_repeat_hard_bce": "A1 repeat", "A2_soft_bce": "A2", "A3_weighted_hard": "A3",
    "A4_weighted_soft_emp": "A4", "A5_selective_thresh": "A5", "UCOGL": "UCOGL",
    "Raw_History": "Raw history", "DGCE_FDAR": "DGCE / FDAR", "Oracle_Reference": "Oracle reference",
}
MECHANISMS = {"gaussian_var": "Gaussian VAR", "gaussian_coupling": "Gaussian coupling",
              "student_t_var": "Student-t VAR", "garch": "GARCH"}
BLUE, TEAL, OCHRE, GREY = "#245785", "#148477", "#a56724", "#647482"
COLORS = {"UCOGL": BLUE, "M2_within_hard": OCHRE, "A2_soft_bce": TEAL, "DGCE_FDAR": TEAL,
          "M1_global_hard": "#805980", "Oracle_Reference": "#273748"}


def finish(fig, out: Path, key: str) -> None:
    for extension in ("pdf", "png"):
        fig.savefig(out / f"{key}.{extension}", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def interval(axis, x, y, lo, hi, **style) -> None:
    axis.errorbar(x, y, yerr=[[max(0.0, y - lo)], [max(0.0, hi - y)]],
                  capsize=2.5, linewidth=1.2, **style)


def framework(out, reliability):
    sample = reliability[(reliability.mechanism == "gaussian_var") & (reliability.R_mean == 16) &
                         (reliability.q_lower > 0.5) & (reliability.q_hat < 1.0)].iloc[0]
    q, ql = float(sample.q_hat), float(sample.q_lower)
    p = sample.p_ref_calibration if sample.reference_sign > 0 else 1.0 - sample.p_ref_calibration
    fig, ax = plt.subplots(figsize=(11.6, 2.55))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    stages = [("Conditional futures", "History and observed condition\n16 independent batches × 40"),
              ("Trajectory distances", "Level + first and second differences\nPooled point and replicate distances"),
              ("Ordinal supervision", f"Example: p̂ = {p:.2f}, q̂ = {q:.2f}\nq lower = {ql:.2f}"),
              ("DGCE geometry", "Shared encoder and weighted BCE\nTraining-only future library")]
    for i, (title, detail) in enumerate(stages):
        x = 0.01 + 0.25 * i
        ax.add_patch(FancyBboxPatch((x, .27), .225, .51, boxstyle="round,pad=0.006,rounding_size=0.02",
                                    edgecolor=BLUE, facecolor="#eef4f8", linewidth=1))
        ax.text(x + .1125, .64, title, ha="center", fontweight="bold", fontsize=11)
        ax.text(x + .1125, .43, detail, ha="center", va="center", fontsize=8.5, linespacing=1.45)
        if i < 3:
            ax.annotate("", xy=(x+.252, .525), xytext=(x+.226, .525), arrowprops={"arrowstyle": "->", "color": GREY})
    ax.text(.01, .10, "Triplet in the independent E2 Gaussian VAR calibration panel", color=GREY, fontsize=8.5)
    finish(fig, out, "figure_01_method")


def distance_reliability(out, budget, reliability, e1):
    valid = e1[(e1.status == "CONVERGED") & (e1.task_mode == "condition_aware")].mechanism
    fixed = budget[(budget.experiment == "fixed_total_budget_B640") & budget.mechanism.isin(valid)]
    ordinal = reliability[reliability.R_mean == 16]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3), layout="constrained")
    for name, group in fixed.groupby("strategy"):
        data = group.groupby("R")[["ranking_error_rate", "bias"]].mean()
        label = "Pool all 640 draws" if name == "Pooled_B" else "Mean of replicate distances"
        for ax, metric in zip(axes[:2], ("ranking_error_rate", "bias")):
            ax.plot(data.index, data[metric], "o-", label=label, color=BLUE if name == "Pooled_B" else OCHRE)
            ax.set(xscale="log", xticks=[1, 2, 4, 8, 16, 32], xlabel="Number of repeats R")
            ax.set_xticklabels([1, 2, 4, 8, 16, 32])
    axes[0].set(ylabel="Pairwise ranking error", title="Fixed-budget ranking")
    axes[1].set(ylabel="Signed distance bias", title="Fixed-budget estimation")
    axes[0].legend(fontsize=7.5, frameon=False)
    decisive = ordinal[ordinal.empirical_majority_decisive]
    curve = decisive.groupby("q_hat")[["held_out_majority_agreement", "empirical_majority_correct"]].mean()
    axes[2].plot(curve.index, curve.held_out_majority_agreement, "o-", color=BLUE, label="Held-out repeat agreement")
    axes[2].plot(curve.index, curve.empirical_majority_correct, "s-", color=TEAL, label="High-budget reference agreement")
    axes[2].plot([.5, 1], [.5, 1], "--", color=GREY, linewidth=.8)
    axes[2].set(xlabel="Calibration repeat agreement", ylabel="Observed fraction", title="Ordinal reliability")
    axes[2].legend(fontsize=7.3, frameon=False)
    finish(fig, out, "figure_02_distance_reliability")


def geometry(out, means):
    fig, axes = plt.subplots(2, 2, figsize=(9.7, 6.3), layout="constrained", sharex=True)
    order = [name for name in METHODS if name in set(means.method)]
    for ax, (mechanism, panel) in zip(axes.ravel(), means[means.metric == "within_c_spearman"].groupby("mechanism", sort=False)):
        show = panel.set_index("method").reindex(order)
        for i, (m, row) in enumerate(show.iterrows()):
            interval(ax, i, row["mean"], row.lo, row.hi, fmt="o", color=COLORS.get(m, GREY))
        ax.set_title(MECHANISMS.get(mechanism, mechanism), loc="left")
        ax.set_ylabel("Within-condition Spearman")
        ax.set_xticks(range(len(order)), [METHODS[m] for m in order], rotation=32, ha="right")
    finish(fig, out, "figure_03_geometry")


def ablations(out, contrast):
    show = contrast[contrast.stratum == "macro"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.0, 4.2), layout="constrained")
    yy = np.arange(len(show))
    ax.axvline(0, color=GREY, linewidth=.75)
    ax.errorbar(show.mean_diff, yy, xerr=[np.maximum(0, show.mean_diff - show.ci_low_cluster_boot),
                                         np.maximum(0, show.ci_high_cluster_boot - show.mean_diff)],
                fmt="o", color=BLUE, capsize=3)
    ax.set(yticks=yy, yticklabels=show.contrast, xlabel="Paired Spearman difference (95% bootstrap interval)")
    ax.invert_yaxis()
    finish(fig, out, "figure_04_ablation")


def generalization(out, e4):
    mappings = [("sweep_G", "G", "Training groups"), ("sweep_A", "A", "Training anchors per group"),
                ("sweep_H", "H", "History length"), ("sweep_M", "M", "Draws per repeat"),
                ("sweep_R_expand", "R", "Repeats at fixed M"), ("sweep_RM_fixed_B", "R", "Repeats at fixed B")]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), layout="constrained")
    rng = np.random.default_rng(42)
    for ax, (sweep, variable, title) in zip(axes.ravel(), mappings):
        subset = e4[e4.sweep == sweep]
        for method, series in subset.groupby("method"):
            groups = series.groupby([variable, "data_seed"]).within_c_spearman.mean().unstack()
            arr = groups.to_numpy()
            boot = arr[:, rng.integers(0, arr.shape[1], (2000, arr.shape[1]))].mean(axis=2)
            lo, hi = np.quantile(boot, [.025, .975], axis=1)
            color = COLORS.get(method, GREY)
            xx = groups.index.to_numpy()
            ax.plot(xx, arr.mean(axis=1), "o-", markersize=3.5, label=METHODS[method], color=color)
            ax.fill_between(xx, lo, hi, alpha=.13, color=color)
        ax.set(xlabel=variable, ylabel="Within-condition Spearman", title=title)
    axes[0, 0].legend(fontsize=8, frameon=False)
    finish(fig, out, "figure_05_generalization")


def retrieval(out, means):
    order = ("Raw_History", "DGCE_FDAR", "M1_global_hard", "M2_within_hard", "UCOGL", "Oracle_Reference")
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), layout="constrained")
    subset = means[(means.mechanism == "macro") & (means.k == 10)]
    for row, (mode, panel) in enumerate(subset.groupby("task_mode", sort=False)):
        for col, metric in enumerate(("retrieval_regret", "energy_score")):
            ax = axes[row, col]
            show = panel[panel.metric == metric].set_index("method").reindex(order)
            for i, (method, values) in enumerate(show.iterrows()):
                interval(ax, i, values["mean"], values.lo, values.hi, fmt="o", color=COLORS.get(method, GREY))
            ax.set_xticks(range(len(order)), [METHODS[m] for m in order], rotation=28, ha="right")
            title = "Condition-aware" if mode == "condition_aware" else "History-only"
            ax.set(title=title, ylabel="Retrieval regret" if col == 0 else "Energy Score")
    finish(fig, out, "figure_06_retrieval")


def rank_error(out, reliability):
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.4), layout="constrained", sharey=True)
    edges = [-np.inf, -.5, 0, .25, .5, 1, 1.5, 2, 3, 5, np.inf]
    for axis, (r, panel) in zip(axes, reliability.groupby("R_mean", sort=True)):
        data = panel.assign(bin=pd.cut(panel.calibration_snr, bins=edges)).groupby("bin", observed=True)
        counts = data.size()
        avg = data[["calibration_snr", "held_out_error", "normal_tail_plugin", "subgaussian_shape_plugin"]].mean()[counts >= 10]
        avg = avg[avg.calibration_snr <= 5]
        axis.plot(avg.calibration_snr, avg.held_out_error, "o-", color=BLUE, label="Held-out error")
        axis.plot(avg.calibration_snr, avg.normal_tail_plugin, "--", color=TEAL, label="Normal tail plug-in")
        axis.plot(avg.calibration_snr, avg.subgaussian_shape_plugin, ":", color=OCHRE, label="Exponential plug-in")
        axis.set(title=f"Mean of R = {r} margins", xlabel="Calibration mean / standard deviation", ylim=(-.02, 1.02))
    axes[0].set_ylabel("Probability of an incorrect ordering")
    axes[0].legend(fontsize=7.8, frameon=False)
    finish(fig, out, "figure_07_margin_error")


def oracle_convergence(out, curves):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.0), layout="constrained", sharex=True)
    palette = [BLUE, TEAL, "#805980", "#b75e25", GREY, "#76853b"]
    for col, (mode, cells) in enumerate(curves.groupby("task_mode", sort=False)):
        for color, (mechanism, rows) in zip(palette, cells.groupby("mechanism", sort=False)):
            alias = MECHANISMS.get(mechanism, mechanism.replace("_", " "))
            for ax, metric in zip(axes[:, col], ("self_spearman", "self_rel_err")):
                ax.plot(rows.m_ref, rows[metric], "o-", color=color, label=alias, markersize=3)
                ax.set_xscale("log", base=2)
        axes[0, col].axhline(.95, color=GREY, linestyle="--", linewidth=.8)
        axes[1, col].axhline(.05, color=GREY, linestyle="--", linewidth=.8)
        axes[0, col].set(title=mode.replace("_", " ").capitalize(), ylabel="Reference-stream Spearman")
        axes[1, col].set(yscale="log", xlabel="Reference trajectories per anchor and stream",
                         ylabel="Relative mean absolute error")
        axes[1, col].set_xticks([512, 1024, 2048, 4096], [512, 1024, 2048, 4096])
    axes[0, 0].legend(fontsize=7, frameon=False, loc="best")
    finish(fig, out, "supplement_e1_oracle_convergence")


def render_figures(out: Path, e3_means, contrasts, e4, e5_means, budget, reliability, e1, e1_curves) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.right": False,
                         "axes.spines.top": False, "pdf.fonttype": 42})
    framework(out, reliability)
    distance_reliability(out, budget, reliability, e1)
    geometry(out, e3_means)
    ablations(out, contrasts)
    generalization(out, e4)
    retrieval(out, e5_means)
    rank_error(out, reliability)
    oracle_convergence(out, e1_curves)
