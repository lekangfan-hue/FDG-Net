"""Render the Gate A diagnostic figure from the archived summary tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[2] / "outputs/RAG-Net/V1.0"
INK, GRAY, RULE = "#172D44", "#52697B", "#DCE5EA"
TEAL, ORANGE, BLUE = "#00796E", "#BB5420", "#4267AB"
SPLIT = (
    ("cantelli_cross_fitted", "Cross-fitted", TEAL, "o", "-"),
    ("gap_agreement", "Gap + agreement", ORANGE, "s", "--"),
    ("agreement", "Agreement", BLUE, "^", "-."),
    ("shuffled_reliability", "Shuffled", GRAY, "D", ":"),
)
FULL = (
    ("cantelli_plugin", "Plug-in", TEAL, "o", "-"),
    ("gap_only", "Gap only", ORANGE, "s", "--"),
    ("variance_only", "Variance only", BLUE, "^", "-."),
    ("uniform", "Uniform", GRAY, "D", ":"),
)
FAMILIES = {"gaussian": "Gaussian", "gaussian_mixture": "Gaussian mixture",
            "student_t": "Student-t", "garch": "GARCH", "rs_var": "RS-VAR"}


def _panel(fig, rect, letter, heading, subtitle):
    ax = fig.add_axes(rect)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(length=0, pad=6, colors=GRAY)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.8, color=RULE)
    ax.text(-.02, 1.28, letter, color="white", fontsize=11, fontweight="bold",
            transform=ax.transAxes, va="center", ha="center",
            bbox=dict(boxstyle="round,pad=.28", facecolor=INK, linewidth=0))
    ax.text(.023, 1.28, heading, fontsize=14, fontweight="bold", va="center",
            transform=ax.transAxes)
    ax.text(-.04, 1.115, subtitle, color=GRAY, fontsize=10.5, transform=ax.transAxes)
    return ax


def _legend(ax, ncols):
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.235), ncol=ncols, frameon=False,
              columnspacing=1.45, handlelength=2.3, fontsize=9.6, borderaxespad=0,
              handletextpad=.6)


def _percent_y(ax, top):
    ax.set_ylim(0, min(1, max(.02, top * 1.12)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1 if top < .1 else 0))


def _risk(ax, table, labels, top):
    x = np.arange(10, 101, 10)
    for key, label, color, marker, style in labels:
        y = table.loc[key, [f"risk_{p}" for p in x]].to_numpy(float)
        ax.plot(x, y, lw=2, ls=style, marker=marker, ms=5.5, color=color, mfc="white",
                mew=1.4, label=label)
    _percent_y(ax, top)
    ax.set_xlim(7, 103)
    ax.set_xticks(x, [f"{p}%" for p in x])
    ax.set_xlabel("Directional terms retained")
    ax.set_ylabel("Label error")
    _legend(ax, 4)


def _bins(ax, table):
    x = np.arange(5)
    highest = 0
    for offset, (key, label, color, *_) in zip((-.19, .19), (SPLIT[0], SPLIT[-1])):
        y = table.loc[key, [f"bin{i}_rate" for i in x]].to_numpy(float)
        valid = np.isfinite(y)
        if valid.any():
            highest = max(highest, y[valid].max())
        ax.bar(x[valid] + offset, y[valid], width=.35, label=label, color=color)
        for i in x[~valid]:
            ax.text(i + offset, .01, "n/a", transform=ax.get_xaxis_transform(), ha="center",
                    color=GRAY, fontsize=8)
    _percent_y(ax, highest)
    ax.set_ylabel("Label error")
    ax.set_xlabel("Reliability weight")
    ax.set_xticks(x, ["[0, .2)", "[.2, .4)", "[.4, .6)", "[.6, .8)", "[.8, 1]"])
    _legend(ax, 2)


def _support(ax, by_mechanism):
    sub = by_mechanism[(by_mechanism.scope == "Near-tie") &
                       (by_mechanism.method == "cantelli_cross_fitted")]
    data = sub.set_index("mechanism").loc[list(FAMILIES)]
    y = np.arange(len(data))[::-1]
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=RULE)
    ax.set_xlim(0, 1)
    ax.set_ylim(-.55, len(data) - .45)
    ax.set_yticks(y, FAMILIES.values())
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.hlines(y, data.ess_fraction, data.triplet_coverage, color="#A9BDC7", lw=2.5)
    ax.scatter(data.triplet_coverage, y, color=BLUE, marker="D", s=65, label="Nonzero coverage")
    ax.scatter(data.ess_fraction, y, color=TEAL, edgecolor="white", linewidth=.9, s=70,
               label="ESS / valid triplets")
    ax.set_xlabel("Share of valid near-tie triplets")
    ax.text(1.05, 1.01, "ESS", transform=ax.transAxes, ha="center", fontweight="bold",
            fontsize=10, color=GRAY)
    for pos, value in zip(y, data.ess):
        ax.text(1.05, pos, f"{value:.1f}", transform=ax.get_yaxis_transform(), ha="center",
                va="center", fontweight="bold", color=INK)
    _legend(ax, 2)


def make_figure(summary, by_mechanism):
    table = summary[summary.scope == "all"].set_index("method", verify_integrity=True)
    cols = [f"risk_{p}" for p in range(10, 101, 10)]
    common_max = table.loc[[line[0] for line in SPLIT + FULL], cols].max().max()
    fig = plt.figure(figsize=(14.8, 10.5), facecolor="white")
    fig.text(.062, .944, "Gate A    /    Reliability of ranking supervision",
             fontsize=22, fontweight="bold", color=INK)
    fig.text(.062, .906, "RAG-Net V1.0     •     5 mechanisms     •     4 dimensions     •     20 sampling budgets"
             "     •     20 data seeds", fontsize=11.5, color=GRAY)
    a = _panel(fig, [.080, .594, .374, .198], "A", "Risk by coverage · split labels",
               "Each direction uses 12 histories. The other half supplies its score.")
    b = _panel(fig, [.585, .594, .374, .198], "B", "Risk by coverage · pooled labels",
               "One label uses all 24 histories. Compare methods within each panel.")
    c = _panel(fig, [.080, .174, .374, .198], "C", "Error by weight interval",
               "Split labels, pooled counts across all valid directional terms.")
    d = _panel(fig, [.585, .174, .374, .198], "D", "Near-tie support",
               "Cross-fitted supervision, with both weights pooled for each triplet.")
    _risk(a, table, SPLIT, common_max)
    _risk(b, table, FULL, common_max)
    _bins(c, table)
    _support(d, by_mechanism)
    fig.text(.062, .028, "A–B show mean empirical risk at each coverage with tied scores averaged. "
             "C uses scores as weights. D reports mean effective sample size (ESS) per panel and budget.",
             fontsize=10, color=GRAY)
    return fig


def main():
    source, dest = OUT / "reliability", OUT / "figures"
    summary, mechanisms = [pd.read_csv(source / f"{name}.csv") for name in ("summary", "by_mechanism")]
    dest.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelpad": 7,
                         "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42}):
        fig = make_figure(summary, mechanisms)
        for ext in ("png", "pdf"):
            fig.savefig(dest / f"gate_a.{ext}", dpi=240, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
