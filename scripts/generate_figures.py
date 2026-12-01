"""Generate all 10 Stage 1 publication-quality figures (300 DPI PNG + vector PDF)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from fdgnet.data import build_generator
from fdgnet.oracle import get_or_build_oracle_bundle
from fdgnet.utils.config import PROJECT_ROOT, load_config
from fdgnet.utils.visualization import (
    GENERATOR_LABELS,
    METHOD_COLORS,
    METHOD_LABELS,
    apply_pub_style,
    save_figure,
)


GENERATORS = [
    "gaussian_var",
    "student_var",
    "mixture_var",
    "var_garch",
    "regime_switching_var",
]
METHODS = ["raw_euclidean", "mse_encoder", "ssl_encoder", "fdar_dgce"]
FIG_DIR = PROJECT_ROOT / "outputs/figures"


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig01_typical_timeseries() -> None:
    """Fig 1: Typical multivariate time series from all 5 stochastic generators."""
    fig, axes = plt.subplots(5, 1, figsize=(10.5, 11.5), sharex=True)
    palette = plt.cm.tab10(np.linspace(0, 0.5, 5))

    for ax, gen_name in zip(axes, GENERATORS):
        cfg = load_config(generator=gen_name)
        gen = build_generator(cfg)
        batch = gen.sample_history_contexts(n_samples=1, split="test", seed=42)
        seq = np.concatenate([batch.history[0], batch.future[0]], axis=0)  # [H+T, D]
        H = batch.history.shape[1]
        t_axis = np.arange(seq.shape[0])

        for d in range(seq.shape[1]):
            ax.plot(t_axis, seq[:, d], lw=1.25, color=palette[d], alpha=0.9, label=f"Var {d+1}")
        ax.axvline(H - 0.5, color="#222222", ls="--", lw=1.2, label="Forecast Origin" if gen_name == GENERATORS[0] else None)
        ax.axvspan(H - 0.5, seq.shape[0] - 1, color="#EAECEE", alpha=0.45)
        ax.set_title(GENERATOR_LABELS[gen_name], loc="left", pad=4)
        ax.set_ylabel("Value")

    axes[-1].set_xlabel("Time Step (History: 0-47 | Future: 48-71)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Figure 1: Typical Multivariate Time Series Across Five Oracle Generators", y=1.015)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    save_figure(fig, FIG_DIR / "fig01_typical_timeseries")


def plot_fig02_conditional_mc_ensembles() -> None:
    """Fig 2: Fixed-history Monte Carlo conditional future trajectory ensembles for all 5 generators."""
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6), sharey=False)

    for ax, gen_name in zip(axes, GENERATORS):
        cfg = load_config(generator=gen_name)
        gen = build_generator(cfg)
        batch = gen.sample_history_contexts(n_samples=6, split="test", seed=42)
        # Pick context with informative dynamics (for mixture, pick balanced-weight anchor)
        idx = 0
        if gen_name == "mixture_var" and "mode_weights" in batch.metadata:
            ent = -np.sum(
                batch.metadata["mode_weights"] * np.log(batch.metadata["mode_weights"] + 1e-8),
                axis=1,
            )
            idx = int(np.argmax(ent))
        hist = batch.history[idx]  # [H, D]
        cond = batch.condition[idx]
        u = float(batch.time_position[idx, 0])
        mc = gen.sample_future_conditional(hist, cond, u, n_mc=48, seed=777)  # [48, T, D]

        H, T = hist.shape[0], mc.shape[1]
        t_h = np.arange(-24, 0)
        t_f = np.arange(0, T)

        ax.plot(t_h, hist[-24:, 0], color="#1B2631", lw=1.8, label="Fixed History (Var 1)")
        for m in range(min(36, mc.shape[0])):
            ax.plot(t_f, mc[m, :, 0], color="#C73E1D", alpha=0.22, lw=0.8)
        q05 = np.quantile(mc[:, :, 0], 0.05, axis=0)
        q50 = np.quantile(mc[:, :, 0], 0.50, axis=0)
        q95 = np.quantile(mc[:, :, 0], 0.95, axis=0)
        ax.plot(t_f, q50, color="#1F618D", lw=2.0, label="Conditional Median")
        ax.plot(t_f, q05, color="#1F618D", lw=1.1, ls=":", label="5%-95% Quantiles")
        ax.plot(t_f, q95, color="#1F618D", lw=1.1, ls=":")
        ax.axvline(-0.5, color="#444444", ls="--", lw=1.0)
        ax.set_title(GENERATOR_LABELS[gen_name])
        ax.set_xlabel("Relative Step")

    axes[0].set_ylabel("Variable 1 Value")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Figure 2: Fixed-History Monte Carlo Conditional Future Ensembles (M=48 Shown)", y=1.09)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig02_conditional_mc_ensembles")


def plot_fig03_conditional_diff_diagnostics() -> None:
    """Fig 3: Controlled 5 statistical-difference scenarios: empirical contrast + method Spearman."""
    diag_path = PROJECT_ROOT / "outputs/metrics/diagnostic_scenarios/diagnostic_scenarios_summary.json"
    diag_data = _load_json(diag_path)

    from experiments.geometry.run_diagnostic_scenarios import ControlledDiagnosticGenerator

    scenario_titles = {
        "same_mean_diff_var": "1. Same Mean,\nDiff Variance",
        "same_mv_diff_temporal": "2. Same Mean/Var,\nDiff Autocorr",
        "same_marginal_diff_coupling": "3. Same Marginals,\nDiff Coupling",
        "same_mv_diff_tail": "4. Same Mean/Var,\nDiff Tail (Kurtosis)",
        "same_mv_diff_multimodal": "5. Same Mean/Var,\nDiff Multimodality",
    }

    fig = plt.figure(figsize=(15.5, 7.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.15], hspace=0.45, wspace=0.30)

    # Top row: visual contrast of two distinct conditional futures per scenario
    c_low = np.array([-2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    c_high = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dummy_h = np.zeros((48, 5), dtype=np.float32)

    for idx, (sc, title) in enumerate(scenario_titles.items()):
        ax = fig.add_subplot(gs[0, idx])
        gen = ControlledDiagnosticGenerator(scenario=sc, base_seed=42)
        s_lo = gen.sample_future_conditional(dummy_h, c_low, 0.5, n_mc=400, seed=11)
        s_hi = gen.sample_future_conditional(dummy_h, c_high, 0.5, n_mc=400, seed=22)

        if sc == "same_mean_diff_var":
            ax.hist(s_lo[:, -1, 0], bins=24, density=True, alpha=0.55, color="#2E86AB", label="Low Var")
            ax.hist(s_hi[:, -1, 0], bins=24, density=True, alpha=0.55, color="#C73E1D", label="High Var")
            ax.set_xlabel("Y(T, d=1)")
        elif sc == "same_mv_diff_temporal":
            lags = np.arange(1, 9)
            ac_lo = [np.corrcoef(s_lo[:, :-l, 0].ravel(), s_lo[:, l:, 0].ravel())[0, 1] for l in lags]
            ac_hi = [np.corrcoef(s_hi[:, :-l, 0].ravel(), s_hi[:, l:, 0].ravel())[0, 1] for l in lags]
            ax.plot(lags, ac_lo, "o-", color="#2E86AB", label="Low ACF")
            ax.plot(lags, ac_hi, "s-", color="#C73E1D", label="High ACF")
            ax.set_xlabel("Lag h")
            ax.set_ylabel("ACF")
        elif sc == "same_marginal_diff_coupling":
            ax.scatter(s_lo[:180, -1, 0], s_lo[:180, -1, 1], s=10, alpha=0.5, color="#2E86AB", label="Neg Corr")
            ax.scatter(s_hi[:180, -1, 0], s_hi[:180, -1, 1], s=10, alpha=0.5, color="#C73E1D", label="Pos Corr")
            ax.set_xlabel("Y(T, d=1)")
            ax.set_ylabel("Y(T, d=2)")
        elif sc == "same_mv_diff_tail":
            ax.hist(np.clip(s_lo[:, 0, 0], -5, 5), bins=30, density=True, alpha=0.55, color="#C73E1D", label="nu=2.5")
            ax.hist(np.clip(s_hi[:, 0, 0], -5, 5), bins=30, density=True, alpha=0.55, color="#2E86AB", label="nu=25")
            ax.set_yscale("log")
            ax.set_xlabel("Y(1, d=1) [log density]")
        elif sc == "same_mv_diff_multimodal":
            ax.hist(s_lo[:, -1, 0], bins=24, density=True, alpha=0.55, color="#2E86AB", label="Unimodal")
            ax.hist(s_hi[:, -1, 0], bins=24, density=True, alpha=0.55, color="#C73E1D", label="Bimodal")
            ax.set_xlabel("Y(T, d=1)")

        ax.set_title(title, fontsize=9.5)
        ax.legend(fontsize=7.5, loc="best")

    # Bottom spanning panel: Spearman comparison across all 5 controlled diagnostic scenarios
    ax_bot = fig.add_subplot(gs[1, :])
    sc_keys = list(scenario_titles.keys())
    x = np.arange(len(sc_keys))
    width = 0.19

    for m_idx, m in enumerate(METHODS):
        means = [diag_data["aggregated"][sc][m]["spearman"]["mean"] for sc in sc_keys]
        stds = [diag_data["aggregated"][sc][m]["spearman"]["std"] for sc in sc_keys]
        ax_bot.bar(
            x + (m_idx - 1.5) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            color=METHOD_COLORS[m],
            label=METHOD_LABELS[m],
            edgecolor="white",
        )

    ax_bot.axhline(0.0, color="#333333", lw=0.8)
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels([scenario_titles[s].replace("\n", " ") for s in sc_keys], fontsize=9)
    ax_bot.set_ylabel("Test Spearman Correlation")
    ax_bot.set_title("Geometry Preservation Under Matched-Moment Controlled Distributional Differences (3 Seeds, Mean ± Std)")
    ax_bot.legend(ncol=4, loc="upper right")
    ax_bot.set_ylim(-0.15, 1.05)

    fig.suptitle("Figure 3: Conditional Distribution Difference Visualization & Controlled Diagnostic Benchmark", y=0.995)
    save_figure(fig, FIG_DIR / "fig03_conditional_diff_diagnostics")


def plot_fig04_oracle_vs_embedding_scatter() -> None:
    """Fig 4: Scatter plots of Oracle W1 vs Embedding L2 distance for all 4 methods."""
    # Showcase on mixture_var (seed 42) & regime_switching_var (seed 42) in a 2x4 grid
    showcase_gens = ["mixture_var", "regime_switching_var"]
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 6.8), sharex="row")

    rng = np.random.default_rng(42)
    for row_idx, gen_name in enumerate(showcase_gens):
        cfg = load_config(
            generator=gen_name,
            experiment="geometry_compare",
            overrides={"oracle": {"random_seed": 42}, "training": {"seed": 42}},
        )
        bundle = get_or_build_oracle_bundle(cfg)
        w1_mat = bundle.test.w1_matrix
        triu = np.triu_indices(w1_mat.shape[0], k=1)
        w1_vals = w1_mat[triu]

        # Subsample 2000 pairs for clean, readable scatter rendering
        n_pairs = len(w1_vals)
        sub_idx = rng.choice(n_pairs, size=min(2000, n_pairs), replace=False)

        for col_idx, method in enumerate(METHODS):
            ax = axes[row_idx, col_idx]
            emb_path = (
                PROJECT_ROOT
                / f"outputs/metrics/geometry_compare/{gen_name}/seed_42/{method}/test_embeddings.npy"
            )
            emb = np.load(emb_path)
            dz_mat = cdist(emb, emb, metric="euclidean")
            dz_vals = dz_mat[triu]
            rho = float(spearmanr(w1_vals, dz_vals).statistic)

            ax.scatter(
                w1_vals[sub_idx],
                dz_vals[sub_idx],
                s=7,
                alpha=0.25,
                color=METHOD_COLORS[method],
                edgecolors="none",
            )
            # Linear trend overlay
            coef = np.polyfit(w1_vals, dz_vals, 1)
            xs = np.linspace(w1_vals.min(), w1_vals.max(), 100)
            ax.plot(xs, np.polyval(coef, xs), color="#1B2631", lw=1.6, ls="--")

            if row_idx == 0:
                ax.set_title(METHOD_LABELS[method])
            if col_idx == 0:
                ax.set_ylabel(f"{GENERATOR_LABELS[gen_name]}\nEmbedding Dist ||Zi - Zj||")
            if row_idx == 1:
                ax.set_xlabel("Oracle Empirical W1(Pi, Pj)")
            ax.text(
                0.05,
                0.90,
                f"Spearman ρ = {rho:.3f}",
                transform=ax.transAxes,
                fontsize=9,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="#CCCCCC"),
            )

    fig.suptitle("Figure 4: Oracle Empirical W1 vs Learned Embedding Distance (Test Anchor Pairs, Seed 42)", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    save_figure(fig, FIG_DIR / "fig04_oracle_vs_embedding_scatter")


def plot_fig05_spearman_comparison(geo_data: dict) -> None:
    """Fig 5: Spearman correlation comparison across all 5 generators and 4 methods."""
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(GENERATORS))
    width = 0.19

    for m_idx, m in enumerate(METHODS):
        means = [geo_data["aggregated"][g][m]["spearman"]["mean"] for g in GENERATORS]
        stds = [geo_data["aggregated"][g][m]["spearman"]["std"] for g in GENERATORS]
        bars = ax.bar(
            x + (m_idx - 1.5) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            color=METHOD_COLORS[m],
            label=METHOD_LABELS[m],
            edgecolor="white",
        )
        for bar, val in zip(bars, means):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                max(val, 0.0) + 0.025,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([GENERATOR_LABELS[g] for g in GENERATORS])
    ax.set_ylabel("Test Spearman Correlation (Higher is Better)")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(ncol=4, loc="upper right")
    ax.set_title("Figure 5: Geometry Preservation (Spearman Correlation) Across Five Stochastic Generators (3 Seeds, Mean ± Std)")
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig05_spearman_comparison")


def plot_fig06_precision_at_k_comparison(geo_data: dict) -> None:
    """Fig 6: Precision@K (K=5, 10, 20) neighborhood retrieval comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    # Left: Precision@10 across all 5 generators
    ax = axes[0]
    x = np.arange(len(GENERATORS))
    width = 0.19
    for m_idx, m in enumerate(METHODS):
        means = [geo_data["aggregated"][g][m]["precision@10"]["mean"] for g in GENERATORS]
        stds = [geo_data["aggregated"][g][m]["precision@10"]["std"] for g in GENERATORS]
        ax.bar(
            x + (m_idx - 1.5) * width,
            means,
            width=width,
            yerr=stds,
            capsize=3,
            color=METHOD_COLORS[m],
            label=METHOD_LABELS[m],
            edgecolor="white",
        )
    ax.set_xticks(x)
    ax.set_xticklabels([GENERATOR_LABELS[g].replace(" ", "\n") for g in GENERATORS], fontsize=8.5)
    ax.set_ylabel("Precision@10 (Higher is Better)")
    ax.set_title("(a) Precision@10 Across Generators")
    ax.set_ylim(0.0, 1.0)
    ax.legend(ncol=2, fontsize=8)

    # Right: Average Precision@K across K in {5, 10, 20} averaged over all 5 generators
    ax2 = axes[1]
    ks = [5, 10, 20]
    for m in METHODS:
        avg_k = [
            float(np.mean([geo_data["aggregated"][g][m][f"precision@{k}"]["mean"] for g in GENERATORS]))
            for k in ks
        ]
        ax2.plot(ks, avg_k, marker="o", lw=2.2, ms=7, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
        for k_val, y_val in zip(ks, avg_k):
            ax2.annotate(f"{y_val:.2f}", (k_val, y_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax2.set_xticks(ks)
    ax2.set_xlabel("Neighborhood Size K")
    ax2.set_ylabel("Mean Precision@K Across 5 Generators")
    ax2.set_title("(b) Retrieval Precision Curve Across K")
    ax2.set_ylim(0.0, 1.0)
    ax2.legend(loc="lower right")

    fig.suptitle("Figure 6: Oracle Neighborhood Identification Accuracy (Precision@K)", y=1.01)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig06_precision_at_k_comparison")


def plot_fig07_local_w1_comparison(geo_data: dict) -> None:
    """Fig 7: Local W1@10 conditional distribution estimation error vs Oracle lower bound."""
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(GENERATORS))
    width = 0.16
    plot_items = METHODS + ["oracle_bound"]

    for idx, item in enumerate(plot_items):
        if item == "oracle_bound":
            means = [geo_data["aggregated"][g]["fdar_dgce"]["oracle_local_w1@10"]["mean"] for g in GENERATORS]
            stds = [geo_data["aggregated"][g]["fdar_dgce"]["oracle_local_w1@10"]["std"] for g in GENERATORS]
            color = "#1E8449"
            label = "Oracle Top-K Bound"
            hatch = "//"
        else:
            means = [geo_data["aggregated"][g][item]["local_w1@10"]["mean"] for g in GENERATORS]
            stds = [geo_data["aggregated"][g][item]["local_w1@10"]["std"] for g in GENERATORS]
            color = METHOD_COLORS[item]
            label = METHOD_LABELS[item]
            hatch = ""

        ax.bar(
            x + (idx - 2.0) * width,
            means,
            width=width,
            yerr=stds,
            capsize=2.5,
            color=color,
            label=label,
            edgecolor="white",
            hatch=hatch,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([GENERATOR_LABELS[g] for g in GENERATORS])
    ax.set_ylabel("Local W1@10 Error (Lower is Better)")
    ax.legend(ncol=5, loc="upper right", fontsize=8.5)
    ax.set_title("Figure 7: Local Conditional Distribution Approximation Error (Local W1@10 vs Oracle Bound)")
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig07_local_w1_comparison")


def plot_fig08_token_loss_ablation() -> None:
    """Fig 8: Distribution Token ablations (DGCE-1..4) and Loss ablations (FDAR-1..4)."""
    abl = _load_json(PROJECT_ROOT / "outputs/metrics/ablation/ablation_summary.json")
    gens = abl["generators"]
    tok_vars = ["DGCE-1", "DGCE-2", "DGCE-3", "DGCE-4"]
    loss_vars = ["FDAR-1", "FDAR-2", "FDAR-3", "FDAR-4"]
    gen_colors = {"mixture_var": "#2E86AB", "var_garch": "#F18F01", "regime_switching_var": "#C73E1D"}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)

    for ax, variants, title, xlabels in [
        (
            axes[0],
            tok_vars,
            "(a) Distribution Token Ablation (DGCE-1 to DGCE-4)",
            ["DGCE-1\n(Loc)", "DGCE-2\n(+Temp)", "DGCE-3\n(+Coup)", "DGCE-4\n(+Tail)"],
        ),
        (
            axes[1],
            loss_vars,
            "(b) FDAR Loss Component Ablation (FDAR-1 to FDAR-4)",
            ["FDAR-1\n(Desc Only)", "FDAR-2\n(Rank Only)", "FDAR-3\n(Desc+Rank)", "FDAR-4\n(Full FDAR)"],
        ),
    ]:
        x = np.arange(len(variants))
        width = 0.24
        for g_idx, g in enumerate(gens):
            means = [abl["aggregated"][g][v]["spearman"]["mean"] for v in variants]
            stds = [abl["aggregated"][g][v]["spearman"]["std"] for v in variants]
            ax.bar(
                x + (g_idx - 1.0) * width,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                color=gen_colors[g],
                label=GENERATOR_LABELS[g],
                edgecolor="white",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8.5)

    axes[0].set_ylabel("Test Spearman Correlation")
    axes[0].set_ylim(0.0, 1.05)
    fig.suptitle("Figure 8: Ablation Study of Four Distribution Tokens and FDAR Loss Components (3 Seeds)", y=1.01)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig08_token_loss_ablation")


def plot_fig09_mc_sensitivity() -> None:
    """Fig 9: Monte Carlo sample count sensitivity (M=32, 64, 128) for Oracle W1 & downstream FDAR."""
    p1 = _load_json(PROJECT_ROOT / "outputs/metrics/phase1_oracle_summary.json")
    stab = _load_json(PROJECT_ROOT / "outputs/metrics/stability/stability_summary.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    ms = [32, 64, 128]

    # Left: Oracle W1 convergence vs M=256 reference across all 5 generators
    ax = axes[0]
    g_colors = ["#1F618D", "#7D3C98", "#2E86AB", "#F18F01", "#C73E1D"]
    for g, col in zip(GENERATORS, g_colors):
        rhos = [p1["mc_convergence"][g][str(m)]["spearman_vs_ref256"] for m in ms]
        ax.plot(ms, rhos, marker="o", lw=2.0, color=col, label=GENERATOR_LABELS[g])
    ax.set_xticks(ms)
    ax.set_xlabel("Monte Carlo Sample Count M")
    ax.set_ylabel("Oracle W1 Spearman vs M=256 Reference")
    ax.set_title("(a) Empirical Oracle W1 Label Convergence")
    ax.set_ylim(0.75, 1.01)
    ax.legend(loc="lower right", fontsize=8)

    # Right: Downstream model Spearman vs M on mixture_var
    ax2 = axes[1]
    for m_name in METHODS:
        means = [stab["mc_samples"][str(m)][m_name]["spearman"]["mean"] for m in ms]
        stds = [stab["mc_samples"][str(m)][m_name]["spearman"]["std"] for m in ms]
        ax2.errorbar(
            ms,
            means,
            yerr=stds,
            marker="s",
            lw=2.0,
            capsize=4,
            color=METHOD_COLORS[m_name],
            label=METHOD_LABELS[m_name],
        )
    ax2.set_xticks(ms)
    ax2.set_xlabel("Monte Carlo Sample Count M")
    ax2.set_ylabel("Downstream Test Spearman (Mixture VAR)")
    ax2.set_title("(b) Downstream Representation Learning Stability vs M")
    ax2.legend(loc="best", fontsize=8.5)

    fig.suptitle("Figure 9: Monte Carlo Sample Size Sensitivity (M = 32, 64, 128)", y=1.01)
    fig.tight_layout()
    save_figure(fig, FIG_DIR / "fig09_mc_sensitivity")


def plot_fig10_sample_size_and_stability() -> None:
    """Fig 10: Sample size sensitivity N in {128..1024} plus nu, regime frequency, and horizon T."""
    stab = _load_json(PROJECT_ROOT / "outputs/metrics/stability/stability_summary.json")
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.5))

    # (a) Sample Size N
    ax = axes[0, 0]
    ns = [128, 256, 512, 1024]
    for m_name in METHODS:
        means = [stab["sample_size"][str(n)][m_name]["spearman"]["mean"] for n in ns]
        stds = [stab["sample_size"][str(n)][m_name]["spearman"]["std"] for n in ns]
        ax.errorbar(ns, means, yerr=stds, marker="o", lw=2.0, capsize=3.5, color=METHOD_COLORS[m_name], label=METHOD_LABELS[m_name])
    ax.set_xticks(ns)
    ax.set_xlabel("Training Anchor Count N (Regime-Switching VAR)")
    ax.set_ylabel("Test Spearman Correlation")
    ax.set_title("(a) Sample Size Sensitivity (N = 128 to 1024)")
    ax.legend(loc="best", fontsize=8)

    # (b) Heavy-tail nu
    ax = axes[0, 1]
    nus = [3, 5, 8]
    for m_name in METHODS:
        means = [stab["heavy_tail_nu"][str(v)][m_name]["spearman"]["mean"] for v in nus]
        stds = [stab["heavy_tail_nu"][str(v)][m_name]["spearman"]["std"] for v in nus]
        ax.errorbar(nus, means, yerr=stds, marker="s", lw=2.0, capsize=3.5, color=METHOD_COLORS[m_name], label=METHOD_LABELS[m_name])
    ax.set_xticks(nus)
    ax.set_xlabel("Student-t Degrees of Freedom ν (Lower = Heavier Tail)")
    ax.set_ylabel("Test Spearman Correlation")
    ax.set_title("(b) Heavy-Tail Robustness (Student-t VAR)")

    # (c) Regime Switching Frequency
    ax = axes[1, 0]
    r_keys = ["high_persistence", "medium_persistence", "high_frequency"]
    r_labels = ["High Persist\n(P_ii=0.96)", "Medium Persist\n(P_ii=0.90)", "High Switch\n(P_ii=0.75)"]
    rx = np.arange(len(r_keys))
    for m_name in METHODS:
        means = [stab["regime_switching_freq"][k][m_name]["spearman"]["mean"] for k in r_keys]
        stds = [stab["regime_switching_freq"][k][m_name]["spearman"]["std"] for k in r_keys]
        ax.errorbar(rx, means, yerr=stds, marker="^", lw=2.0, capsize=3.5, color=METHOD_COLORS[m_name], label=METHOD_LABELS[m_name])
    ax.set_xticks(rx)
    ax.set_xticklabels(r_labels)
    ax.set_xlabel("Regime Switching Regime")
    ax.set_ylabel("Test Spearman Correlation")
    ax.set_title("(c) Regime Switching Frequency Sensitivity")

    # (d) Prediction Length T
    ax = axes[1, 1]
    ts = [12, 24, 48]
    for m_name in METHODS:
        means = [stab["prediction_length"][str(t)][m_name]["spearman"]["mean"] for t in ts]
        stds = [stab["prediction_length"][str(t)][m_name]["spearman"]["std"] for t in ts]
        ax.errorbar(ts, means, yerr=stds, marker="D", lw=2.0, capsize=3.5, color=METHOD_COLORS[m_name], label=METHOD_LABELS[m_name])
    ax.set_xticks(ts)
    ax.set_xlabel("Prediction Horizon Length T (VAR-GARCH)")
    ax.set_ylabel("Test Spearman Correlation")
    ax.set_title("(d) Prediction Length Sensitivity (T = 12, 24, 48)")

    fig.suptitle("Figure 10: Statistical Stability Across Sample Size, Tail Heaviness, Switching Frequency, and Horizon", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    save_figure(fig, FIG_DIR / "fig10_sample_size_and_stability")


def main() -> None:
    apply_pub_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    geo_data = _load_json(PROJECT_ROOT / "outputs/metrics/geometry_compare/geometry_compare_summary.json")

    plot_fig01_typical_timeseries()
    plot_fig02_conditional_mc_ensembles()
    plot_fig03_conditional_diff_diagnostics()
    plot_fig04_oracle_vs_embedding_scatter()
    plot_fig05_spearman_comparison(geo_data)
    plot_fig06_precision_at_k_comparison(geo_data)
    plot_fig07_local_w1_comparison(geo_data)
    plot_fig08_token_loss_ablation()
    plot_fig09_mc_sensitivity()
    plot_fig10_sample_size_and_stability()
    print(f"All 10 figures (PNG 300 DPI + PDF) saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
