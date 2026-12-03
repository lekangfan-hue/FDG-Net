"""Generate all 10 required V2 publication-quality figures under reports/v2_history_conditioned/figures/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.utils.visualization import apply_pub_style
from fdgnet.v2.data import apply_input_ablation, get_or_build_v2_bundle
from fdgnet.v2.training import load_v2_config


FIG_DIR = PROJECT_ROOT / "reports/v2_history_conditioned/figures"
METRICS_DIR = PROJECT_ROOT / "reports/v2_history_conditioned/metrics"

MODES = ["history_only", "condition_only", "joint"]
MODE_LABELS = {
    "history_only": "Mode A: History-only",
    "condition_only": "Mode B: Condition-only",
    "joint": "Mode C: Joint",
}
ABLATIONS = [
    "full",
    "drop_condition",
    "drop_history",
    "shuffle_history",
    "shuffle_condition",
    "shuffle_time",
]
ABL_SHORT = {
    "full": "Full\n(X, C)",
    "drop_condition": "Hist-only\n(X, 0)",
    "drop_history": "Cond-only\n(0, C)",
    "shuffle_history": "Hist-shuf\n(in-grp)",
    "shuffle_condition": "Cond-shuf\n(x-grp)",
    "shuffle_time": "Time-shuf\n(perm t)",
}
METHOD_LABELS = {
    "raw_euclidean": "Raw Euclidean",
    "mse_encoder": "MSE Encoder",
    "ssl_encoder": "SSL Encoder",
    "fdar_dgce": "FDAR / DGCE",
}
METHOD_COLORS = {
    "raw_euclidean": "#7F8C8D",
    "mse_encoder": "#2E86AB",
    "ssl_encoder": "#F18F01",
    "fdar_dgce": "#C73E1D",
}
MECH_LABELS = {
    "temporal": "Temporal AR(1)",
    "coupling": "Cross-Var Coupling",
    "heavy_tail": "Heavy-Tail (Student-t)",
    "multimodal": "Multimodal Mixture",
}


def _save_png(fig: plt.Figure, filename: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_01_oracle_state_posterior(p2a: dict) -> None:
    """01: Oracle Bayesian posterior accuracy, NLL, Brier score, and entropy across 4 mechanisms."""
    mechs = ["temporal", "coupling", "heavy_tail", "multimodal"]
    mv = p2a["mechanism_validation"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    x = np.arange(len(mechs))

    accs = [mv[m]["posterior_diagnostics"]["accuracy"] for m in mechs]
    briers = [mv[m]["posterior_diagnostics"]["brier_score"] for m in mechs]
    nlls = [mv[m]["posterior_diagnostics"]["nll"] for m in mechs]
    ents = [mv[m]["posterior_diagnostics"]["normalized_entropy"] for m in mechs]

    ax = axes[0]
    bars = ax.bar(x, accs, color=["#1F618D", "#2E86AB", "#F18F01", "#C73E1D"], width=0.55)
    ax.axhline(1.0 / 3.0, color="#444444", ls="--", lw=1.2, label="Random Chance (1/3)")
    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.02, f"{v:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([MECH_LABELS[m] for m in mechs], rotation=12)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Exact Bayesian Posterior Accuracy")
    ax.set_title("(a) Latent State Identifiability from Observable History")
    ax.legend(loc="lower right")

    ax2 = axes[1]
    w = 0.25
    ax2.bar(x - w, nlls, width=w, color="#2E86AB", label="Posterior NLL")
    ax2.bar(x, briers, width=w, color="#F18F01", label="Brier Score")
    ax2.bar(x + w, ents, width=w, color="#7D3C98", label="Norm. Entropy")
    ax2.set_xticks(x)
    ax2.set_xticklabels([MECH_LABELS[m] for m in mechs], rotation=12)
    ax2.set_ylabel("Uncertainty / Calibration Metric (Lower = Sharper)")
    ax2.set_title("(b) Posterior Calibration & Uncertainty Diagnostics")
    ax2.legend(loc="upper left")

    fig.suptitle("Figure 1: Exact Bayesian Posterior Diagnostics Across Four Statistical Mechanisms", y=1.01)
    fig.tight_layout()
    _save_png(fig, "01_oracle_state_posterior.png")


def plot_02_history_autocorrelation() -> None:
    """02: Empirical history autocorrelation by latent state S vs Time-shuffle destruction."""
    cfg = load_v2_config(PROJECT_ROOT / "configs/v2/phase2a_temporal.yaml")
    bundle = get_or_build_v2_bundle(cfg, mechanism="temporal", dependency_mode="joint", seed=42)
    h_orig = bundle.test.history_norm
    h_shuf, _ = apply_input_ablation(
        bundle.test.history_norm, bundle.test.condition_norm, bundle.test.group_id, "shuffle_time", seed=42
    )
    states = bundle.test.true_state
    phis = [0.15, 0.50, 0.82]
    colors = ["#2E86AB", "#F18F01", "#C73E1D"]
    lags = np.arange(1, 9)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), sharey=True)
    for ax, arr, title in [
        (axes[0], h_orig, "(a) Original Histories X (Ordered Time)"),
        (axes[1], h_shuf, "(b) After Time-Shuffle Ablation (Marginal Preserved)"),
    ]:
        for k in range(3):
            sub = arr[states == k]
            ac_vals = [
                float(np.mean([np.corrcoef(sub[:, :-l, d].ravel(), sub[:, l:, d].ravel())[0, 1] for d in range(sub.shape[2])]))
                for l in lags
            ]
            ax.plot(lags, ac_vals, marker="o", lw=2.0, color=colors[k], label=f"State s{k+1} (φ={phis[k]:.2f})")
            if ax is axes[0]:
                ax.plot(lags, [phis[k] ** l for l in lags], ls="--", lw=1.1, color=colors[k], alpha=0.6)
        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.set_xlabel("Time Lag h")
        ax.set_xticks(lags)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8.5)

    axes[0].set_ylabel("Empirical Autocorrelation (Dashed = Theoretical φ^h)")
    fig.suptitle("Figure 2: Temporal Dependence Structure by Latent State and Effect of Time-Shuffle", y=1.01)
    fig.tight_layout()
    _save_png(fig, "02_history_autocorrelation.png")


def plot_03_condition_group_distribution() -> None:
    """03: Within-group vs Between-group Oracle W1 distributions across Modes A, B, C."""
    cfg = load_v2_config(PROJECT_ROOT / "configs/v2/phase2a_temporal.yaml")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    for ax, mode in zip(axes, MODES):
        bundle = get_or_build_v2_bundle(cfg, mechanism="temporal", dependency_mode=mode, seed=42)
        w1 = bundle.test.w1_matrix
        gids = bundle.test.group_id
        n = len(gids)
        triu = np.triu_indices(n, k=1)
        same_g = gids[triu[0]] == gids[triu[1]]
        w_within = w1[triu][same_g]
        w_between = w1[triu][~same_g]

        if np.std(w_within) < 1e-8:
            ax.axvline(float(np.mean(w_within)), color="#C73E1D", lw=2.5, label=f"Within-Group (exact {np.mean(w_within):.3f})")
        else:
            ax.hist(w_within, bins=24, density=True, alpha=0.60, color="#C73E1D", label=f"Within-Group (μ={np.mean(w_within):.3f})")
        ax.hist(w_between, bins=24, density=True, alpha=0.50, color="#2E86AB", label=f"Between-Group (μ={np.mean(w_between):.3f})")
        ax.set_title(MODE_LABELS[mode])
        ax.set_xlabel("Oracle Empirical W1(Pi, Pj) [MC-A]")
        ax.legend(fontsize=8.5)

    axes[0].set_ylabel("Pairwise Density")
    fig.suptitle("Figure 3: Condition-Group Oracle W1 Distribution (Within-Group vs Between-Group, Test Split)", y=1.01)
    fig.tight_layout()
    _save_png(fig, "03_condition_group_distribution.png")


def plot_04_global_spearman(p2a: dict) -> None:
    """04: Global Spearman across 3 dependency modes for FDAR ablations & V1 baselines."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), sharey=True)
    agg = p2a["aggregated"]

    plot_entries = [
        ("fdar_dgce", "full", "FDAR\nFull", "#C73E1D"),
        ("fdar_dgce", "drop_condition", "FDAR\nHist", "#E67E22"),
        ("fdar_dgce", "drop_history", "FDAR\nCond", "#8E44AD"),
        ("fdar_dgce", "shuffle_history", "FDAR\nH-shuf", "#5D6D7E"),
        ("fdar_dgce", "shuffle_condition", "FDAR\nC-shuf", "#16A085"),
        ("fdar_dgce", "shuffle_time", "FDAR\nT-shuf", "#D35400"),
        ("raw_euclidean", "full", "Raw\nEucl", "#7F8C8D"),
        ("mse_encoder", "full", "MSE\nFull", "#2E86AB"),
        ("ssl_encoder", "full", "SSL\nFull", "#F18F01"),
    ]

    for ax, mode in zip(axes, MODES):
        means, lows, highs, labels, colors = [], [], [], [], []
        for meth, ab, lbl, col in plot_entries:
            m = agg[mode][meth][ab]["metrics"]["global_spearman"]
            val = m["mean"] if np.isfinite(m["mean"]) else 0.0
            lo = m["cluster_ci_low"] if np.isfinite(m["cluster_ci_low"]) else val
            hi = m["cluster_ci_high"] if np.isfinite(m["cluster_ci_high"]) else val
            means.append(val)
            lows.append(max(0.0, val - lo))
            highs.append(max(0.0, hi - val))
            labels.append(lbl)
            colors.append(col)

        x = np.arange(len(plot_entries))
        bars = ax.bar(x, means, yerr=[lows, highs], capsize=2.5, color=colors, edgecolor="white")
        for idx, (meth, ab, _, _) in enumerate(plot_entries):
            raw_v = agg[mode][meth][ab]["metrics"]["global_spearman"]["mean"]
            txt = "NA" if not np.isfinite(raw_v) else f"{raw_v:.2f}"
            ax.text(idx, max(means[idx], 0.0) + highs[idx] + 0.025, txt, ha="center", fontsize=7.2)
        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(MODE_LABELS[mode])
        ax.set_ylim(-0.15, 1.15)

    axes[0].set_ylabel("Test Global Spearman (3 Seeds, 95% Cluster CI)")
    fig.suptitle("Figure 4: Global Geometry Preservation Across Dependency Modes, Input Ablations & Baselines", y=1.01)
    fig.tight_layout()
    _save_png(fig, "04_global_spearman.png")


def plot_05_within_condition_spearman(p2a: dict) -> None:
    """05: Core Within-Condition Spearman directly measuring History-Conditioned Geometry."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharey=True)
    agg = p2a["aggregated"]

    plot_entries = [
        ("fdar_dgce", "full", "FDAR\nFull", "#C73E1D"),
        ("fdar_dgce", "drop_condition", "FDAR\nHist", "#E67E22"),
        ("fdar_dgce", "drop_history", "FDAR\nCond", "#8E44AD"),
        ("fdar_dgce", "shuffle_history", "FDAR\nH-shuf", "#5D6D7E"),
        ("fdar_dgce", "shuffle_condition", "FDAR\nC-shuf", "#16A085"),
        ("fdar_dgce", "shuffle_time", "FDAR\nT-shuf", "#D35400"),
        ("raw_euclidean", "full", "Raw\nEucl", "#7F8C8D"),
        ("mse_encoder", "full", "MSE\nFull", "#2E86AB"),
        ("ssl_encoder", "full", "SSL\nFull", "#F18F01"),
    ]

    for ax, mode in zip(axes, MODES):
        means, lows, highs, labels, colors, is_na = [], [], [], [], [], []
        for meth, ab, lbl, col in plot_entries:
            m = agg[mode][meth][ab]["metrics"]["within_c_spearman"]
            na = not np.isfinite(m["mean"])
            val = 0.0 if na else m["mean"]
            lo = val if na or not np.isfinite(m["cluster_ci_low"]) else m["cluster_ci_low"]
            hi = val if na or not np.isfinite(m["cluster_ci_high"]) else m["cluster_ci_high"]
            means.append(val)
            lows.append(max(0.0, val - lo))
            highs.append(max(0.0, hi - val))
            labels.append(lbl)
            colors.append("#D5D8DC" if na else col)
            is_na.append(na)

        x = np.arange(len(plot_entries))
        ax.bar(x, means, yerr=[lows, highs], capsize=2.5, color=colors, edgecolor="white")
        for idx, na in enumerate(is_na):
            if na:
                ax.text(idx, 0.04, "NA\n(deg)", ha="center", va="bottom", fontsize=7.0, color="#666666", fontweight="bold")
            else:
                ax.text(idx, max(means[idx], 0.0) + highs[idx] + 0.025, f"{means[idx]:.2f}", ha="center", fontsize=7.2)

        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_title(MODE_LABELS[mode])
        ax.set_ylim(-0.20, 1.12)

    axes[0].set_ylabel("Within-Condition Spearman (C_i = C_j, 95% Cluster CI)")
    fig.suptitle("Figure 5: Within-Condition Geometry Preservation (Direct Test of History Information)", y=1.01)
    fig.tight_layout()
    _save_png(fig, "05_within_condition_spearman.png")


def plot_06_precision_at_k(p2a: dict) -> None:
    """06: Tie-aware Within-Condition Precision@1, @3, @5 on History-only and Joint modes."""
    agg = p2a["aggregated"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), sharey=True)
    ks = [1, 3, 5]
    entries = [
        ("fdar_dgce", "full", "FDAR Full", "#C73E1D", "o"),
        ("fdar_dgce", "drop_condition", "FDAR History-only", "#E67E22", "s"),
        ("fdar_dgce", "drop_history", "FDAR Condition-only (Chance)", "#8E44AD", "x"),
        ("fdar_dgce", "shuffle_history", "FDAR History-shuffle", "#5D6D7E", "^"),
        ("fdar_dgce", "shuffle_time", "FDAR Time-shuffle", "#D35400", "v"),
        ("mse_encoder", "full", "MSE Encoder (Full)", "#2E86AB", "D"),
        ("ssl_encoder", "full", "SSL Encoder (Full)", "#F18F01", "P"),
        ("raw_euclidean", "full", "Raw Euclidean (Full)", "#7F8C8D", "*"),
    ]

    for ax, mode in zip(axes, ["history_only", "joint"]):
        for meth, ab, lbl, col, mk in entries:
            vals = [agg[mode][meth][ab]["metrics"][f"within_c_precision@{k}"]["mean"] for k in ks]
            ax.plot(ks, vals, marker=mk, lw=2.0, ms=6.5, color=col, label=lbl)
        ax.plot(ks, [k / 11.0 for k in ks], ls=":", color="#222222", lw=1.4, label="Exact Chance (K/11)")
        ax.set_xticks(ks)
        ax.set_xlabel("Within-Group Neighborhood Size K (out of 11)")
        ax.set_title(MODE_LABELS[mode])
        ax.set_ylim(0.0, 1.0)
        ax.legend(fontsize=7.6, loc="upper left", ncol=2)

    axes[0].set_ylabel("Tie-Aware Within-Condition Precision@K")
    fig.suptitle("Figure 6: Within-Condition Top-K Neighbor Retrieval Accuracy (Tie-Aware)", y=1.01)
    fig.tight_layout()
    _save_png(fig, "06_precision_at_k.png")


def plot_07_local_w1(p2a: dict) -> None:
    """07: Independent MC-B Within-Condition Local W1@3 and @5 vs Oracle lower bound."""
    agg = p2a["aggregated"]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    entries = [
        ("fdar_dgce", "full", "FDAR\nFull", "#C73E1D"),
        ("fdar_dgce", "drop_condition", "FDAR\nHist-only", "#E67E22"),
        ("fdar_dgce", "drop_history", "FDAR\nCond-only", "#8E44AD"),
        ("fdar_dgce", "shuffle_history", "FDAR\nHist-shuf", "#5D6D7E"),
        ("fdar_dgce", "shuffle_time", "FDAR\nTime-shuf", "#D35400"),
        ("raw_euclidean", "full", "Raw\nEucl", "#7F8C8D"),
        ("mse_encoder", "full", "MSE\nFull", "#2E86AB"),
        ("ssl_encoder", "full", "SSL\nFull", "#F18F01"),
    ]

    for ax, mode in zip(axes, ["history_only", "joint"]):
        x = np.arange(len(entries))
        w = 0.36
        v3 = [agg[mode][m][a]["metrics"]["within_c_local_w1@3"]["mean"] for m, a, _, _ in entries]
        v5 = [agg[mode][m][a]["metrics"]["within_c_local_w1@5"]["mean"] for m, a, _, _ in entries]
        o3 = agg[mode]["fdar_dgce"]["full"]["metrics"]["oracle_within_c_local_w1@3"]["mean"]
        o5 = agg[mode]["fdar_dgce"]["full"]["metrics"]["oracle_within_c_local_w1@5"]["mean"]

        ax.bar(x - w / 2, v3, width=w, color="#C73E1D", alpha=0.88, label="Model Local W1@3")
        ax.bar(x + w / 2, v5, width=w, color="#2E86AB", alpha=0.88, label="Model Local W1@5")
        ax.axhline(o3, color="#1E8449", ls="--", lw=1.6, label=f"Oracle Bound@3 ({o3:.3f})")
        ax.axhline(o5, color="#145A32", ls=":", lw=1.6, label=f"Oracle Bound@5 ({o5:.3f})")

        ymin = min(o3, o5) * 0.94
        ymax = max(max(v3), max(v5)) * 1.04
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels([e[2] for e in entries], fontsize=8.0)
        ax.set_ylabel("Within-Condition Local W1 [MC-B] (Lower is Better)")
        ax.set_title(MODE_LABELS[mode])
        ax.legend(fontsize=7.8, loc="upper right")

    fig.suptitle("Figure 7: Within-Condition Local W1 Approximation Error Using Independent MC-B Samples", y=1.01)
    fig.tight_layout()
    _save_png(fig, "07_local_w1.png")


def plot_08_input_ablation_heatmap(p2a: dict, p2b: dict) -> None:
    """08: Input ablation heatmaps for Phase 2A (3 modes x 6 ablations) and Phase 2B (4 mechanisms)."""
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6))

    # Panel (a): Phase 2A Global Spearman
    g_mat = np.zeros((len(MODES), len(ABLATIONS)))
    wc_mat = np.zeros((len(MODES), len(ABLATIONS)))
    for i, mode in enumerate(MODES):
        for j, ab in enumerate(ABLATIONS):
            g_mat[i, j] = p2a["aggregated"][mode]["fdar_dgce"][ab]["metrics"]["global_spearman"]["mean"]
            wc_mat[i, j] = p2a["aggregated"][mode]["fdar_dgce"][ab]["metrics"]["within_c_spearman"]["mean"]

    ab_cols = ["Full", "Hist-only", "Cond-only", "Hist-shuf", "Cond-shuf", "Time-shuf"]
    mode_rows = ["History-only", "Condition-only", "Joint"]

    sns.heatmap(
        g_mat,
        ax=axes[0],
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        xticklabels=ab_cols,
        yticklabels=mode_rows,
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("(a) Phase 2A: Global Spearman")
    axes[0].tick_params(axis="x", rotation=30)

    # Panel (b): Phase 2A Within-Condition Spearman (NA shown explicitly)
    annot_wc = np.empty_like(wc_mat, dtype=object)
    for i in range(wc_mat.shape[0]):
        for j in range(wc_mat.shape[1]):
            annot_wc[i, j] = "NA" if not np.isfinite(wc_mat[i, j]) else f"{wc_mat[i, j]:.2f}"
    sns.heatmap(
        np.where(np.isfinite(wc_mat), wc_mat, np.nan),
        ax=axes[1],
        annot=annot_wc,
        fmt="",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        xticklabels=ab_cols,
        yticklabels=mode_rows,
        cbar_kws={"shrink": 0.8},
        mask=~np.isfinite(wc_mat),
    )
    for i in range(wc_mat.shape[0]):
        for j in range(wc_mat.shape[1]):
            if not np.isfinite(wc_mat[i, j]):
                axes[1].text(j + 0.5, i + 0.5, "NA\n(deg)", ha="center", va="center", fontsize=8, color="#555555", fontweight="bold")
    axes[1].set_facecolor("#EAECEE")
    axes[1].set_title("(b) Phase 2A: Within-Condition Spearman")
    axes[1].tick_params(axis="x", rotation=30)

    # Panel (c): Phase 2B All 4 Mechanisms under Joint mode (Within-Condition Spearman)
    mechs = p2b["mechanisms"]
    b_cols = ["FDAR Full", "FDAR Hist-only", "FDAR Hist-shuf", "FDAR Time-shuf", "MSE Full", "SSL Full", "Raw Eucl"]
    b_mat = np.zeros((len(mechs), len(b_cols)))
    for i, mech in enumerate(mechs):
        ag = p2b["aggregated"][mech]["joint"]
        b_mat[i, 0] = ag["fdar_dgce"]["full"]["metrics"]["within_c_spearman"]["mean"]
        b_mat[i, 1] = ag["fdar_dgce"]["drop_condition"]["metrics"]["within_c_spearman"]["mean"]
        b_mat[i, 2] = ag["fdar_dgce"]["shuffle_history"]["metrics"]["within_c_spearman"]["mean"]
        b_mat[i, 3] = ag["fdar_dgce"]["shuffle_time"]["metrics"]["within_c_spearman"]["mean"]
        b_mat[i, 4] = ag["mse_encoder"]["full"]["metrics"]["within_c_spearman"]["mean"]
        b_mat[i, 5] = ag["ssl_encoder"]["full"]["metrics"]["within_c_spearman"]["mean"]
        b_mat[i, 6] = ag["raw_euclidean"]["full"]["metrics"]["within_c_spearman"]["mean"]

    sns.heatmap(
        b_mat,
        ax=axes[2],
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        vmin=-0.1,
        vmax=0.95,
        xticklabels=b_cols,
        yticklabels=[MECH_LABELS[m] for m in mechs],
        cbar_kws={"shrink": 0.8},
    )
    axes[2].set_title("(c) Phase 2B: 4 Mechanisms Within-C Spearman (Joint)")
    axes[2].tick_params(axis="x", rotation=30)

    fig.suptitle("Figure 8: Input Ablation & Four-Mechanism Geometry Preservation Heatmaps", y=1.02)
    fig.tight_layout()
    _save_png(fig, "08_input_ablation_heatmap.png")


def plot_09_posterior_confusion_matrix(p2a: dict) -> None:
    """09: Exact Bayesian Posterior Confusion Matrices across all 4 statistical mechanisms."""
    mechs = ["temporal", "coupling", "heavy_tail", "multimodal"]
    mv = p2a["mechanism_validation"]
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.6))

    for ax, m in zip(axes, mechs):
        cm = np.asarray(mv[m]["posterior_diagnostics"]["confusion_matrix"], dtype=np.float64)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        acc = mv[m]["posterior_diagnostics"]["accuracy"]
        sns.heatmap(
            cm_norm,
            ax=ax,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=["s1", "s2", "s3"],
            yticklabels=["s1", "s2", "s3"],
            cbar=False,
        )
        ax.set_title(f"{MECH_LABELS[m]}\n(Acc = {acc:.3f})")
        ax.set_xlabel("MAP Predicted State")
        if m == mechs[0]:
            ax.set_ylabel("True Latent State")

    fig.suptitle("Figure 9: Exact Bayesian Posterior Confusion Matrices (Observable History Only)", y=1.04)
    fig.tight_layout()
    _save_png(fig, "09_posterior_confusion_matrix.png")


def plot_10_seed_stability() -> None:
    """10: Multi-seed stability across seeds 42, 102, 202 for Phase 2A."""
    df = pd.read_csv(METRICS_DIR / "per_seed.csv")
    fdar = df[df["method"] == "fdar_dgce"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.6))
    mode_colors = {"history_only": "#2E86AB", "condition_only": "#F18F01", "joint": "#C73E1D"}
    offsets = {"history_only": -0.22, "condition_only": 0.0, "joint": 0.22}

    for ax, col, title in [
        (axes[0], "global_spearman", "(a) Global Spearman Across Seeds (42, 102, 202)"),
        (axes[1], "within_c_spearman", "(b) Within-Condition Spearman Across Seeds"),
    ]:
        for mode in MODES:
            sub_m = fdar[fdar["dependency_mode"] == mode]
            xs, ys, means = [], [], []
            for j, ab in enumerate(ABLATIONS):
                vals = sub_m[sub_m["ablation"] == ab][col].dropna().values
                for v in vals:
                    xs.append(j + offsets[mode])
                    ys.append(v)
                if len(vals) > 0:
                    ax.plot(
                        [j + offsets[mode] - 0.07, j + offsets[mode] + 0.07],
                        [np.mean(vals), np.mean(vals)],
                        color=mode_colors[mode],
                        lw=2.5,
                    )
            ax.scatter(xs, ys, s=42, alpha=0.85, color=mode_colors[mode], label=MODE_LABELS[mode])
        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.set_xticks(np.arange(len(ABLATIONS)))
        ax.set_xticklabels([ABL_SHORT[a] for a in ABLATIONS], fontsize=8.0)
        ax.set_ylabel("Spearman Correlation")
        ax.set_title(title)
        ax.set_ylim(-0.20, 1.08)
        ax.legend(fontsize=8.2, loc="lower left")

    fig.suptitle("Figure 10: Seed-Level Reproducibility & Stability Across 3 Pilot Random Seeds", y=1.01)
    fig.tight_layout()
    _save_png(fig, "10_seed_stability.png")


def main() -> None:
    apply_pub_style()
    with open(METRICS_DIR / "summary.json", "r", encoding="utf-8") as f:
        p2a = json.load(f)
    with open(METRICS_DIR / "phase2b_summary.json", "r", encoding="utf-8") as f:
        p2b = json.load(f)

    plot_01_oracle_state_posterior(p2a)
    plot_02_history_autocorrelation()
    plot_03_condition_group_distribution()
    plot_04_global_spearman(p2a)
    plot_05_within_condition_spearman(p2a)
    plot_06_precision_at_k(p2a)
    plot_07_local_w1(p2a)
    plot_08_input_ablation_heatmap(p2a, p2b)
    plot_09_posterior_confusion_matrix(p2a)
    plot_10_seed_stability()
    print(f"All 10 V2 figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
