"""Build the V2.3 publication figures from independent seed summaries."""

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from .analysis import METHODS, SeedIntervals
from .design import OUT, config
from .metrics import BUCKETS


COLORS = dict(zip([*METHODS, "Single-cloud ranking", "Oracle Ranking"],
                  ["#ad451f", "#704cb0", "#248179", "#234f9c", "#535e6c", "#859343"]))
FAMILY_LABELS = ["Gaussian", "Student-t", "Gaussian\nMixture", "GARCH", "RS-VAR"]


def summaries(frame, groups, metric, ci):
    seeds = frame.groupby([*groups, "data_seed"], sort=True)[metric].mean()
    result = []
    for tags, group in seeds.groupby(level=groups[0] if len(groups) == 1 else groups):
        if not isinstance(tags, tuple):
            tags = (tags,)
        result.append(dict(zip(groups, tags)) | ci.summary(group.to_numpy()))
    return pd.DataFrame(result)


def errors(frame):
    return np.maximum(0, np.vstack((frame["mean"] - frame.ci_low, frame.ci_high - frame["mean"])))


def save(fig, payload, destination, name):
    fig.savefig(destination / f"{name}.pdf")
    fig.savefig(destination / f"{name}.png", dpi=230)
    payload.to_csv(destination / f"{name}.csv", index=False)
    plt.close(fig)


def axis_plot(dist, cfg, ci, dst, name, factor, other, metric, ylabel, color):
    fixed = max(cfg[other])
    table = summaries(dist.loc[dist[other] == fixed], [factor], metric, ci)
    table[other] = fixed
    fig, ax = plt.subplots(figsize=(4.4, 3.2), layout="constrained")
    ax.errorbar(table[factor], table["mean"], yerr=errors(table), color=color, marker="o", capsize=3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(cfg[factor], cfg[factor])
    ax.set(xlabel=f"{factor} ({other} = {fixed})", ylabel=ylabel)
    ax.grid(axis="y", color="#dbe1e9")
    save(fig, table, dst, name)


def heatmap(dist, cfg, ci, dst, name, metric, title, cmap, decimals):
    table = summaries(dist, ["M", "R"], metric, ci)
    fig, ax = plt.subplots(figsize=(8.1, 4.1), layout="constrained")
    matrix = table.pivot(index="M", columns="R", values="mean")
    heat = ax.imshow(matrix, cmap=cmap, aspect="auto", origin="lower")
    for row in table.itertuples():
        i, j = cfg["M"].index(row.M), cfg["R"].index(row.R)
        shade = heat.cmap(heat.norm(row.mean))
        lum = .2126 * shade[0] + .7152 * shade[1] + .0722 * shade[2]
        ax.text(j, i, f"{row.mean:.{decimals}f}\n[{row.ci_low:.{decimals}f}, {row.ci_high:.{decimals}f}]",
                ha="center", va="center", fontsize=8, color="#18202b" if lum > .53 else "white")
    ax.set_xticks(range(len(cfg["R"])), cfg["R"])
    ax.set_yticks(range(len(cfg["M"])), cfg["M"])
    ax.set(xlabel="Future trajectories per cloud, R", ylabel="History windows, M", title=f"{title} and 95% CI")
    fig.colorbar(heat, ax=ax, fraction=.024, pad=.03)
    save(fig, table, dst, name)


def gap_plot(gap, ci, dst):
    table = summaries(gap, ["method", "gap"], "pairwise_error", ci)
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
    levels = np.arange(len(BUCKETS))
    for i, method in enumerate(COLORS):
        curve = table.loc[table.method == method].set_index("gap").reindex(BUCKETS)
        ax.errorbar(levels + (i - 2.5) * .034, curve["mean"], yerr=errors(curve), color=COLORS[method],
                    marker=["s", "^", "o", "D", "P", "x"][i], capsize=2, label=method, linewidth=1.15)
    ax.set_xticks(levels, BUCKETS)
    ax.set(xlabel="Within-panel oracle-gap quartile", ylabel="Pairwise ranking error")
    ax.set_ylim(bottom=-.015)
    ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    ax.grid(axis="y", color="#dbe1e9")
    save(fig, table, dst, "08_gap_ranking_error")


def calibration_plot(cal, ci, dst):
    cal = cal.loc[cal.method.isin(METHODS)].copy()
    cal["p_weight"] = cal.probability * cal.n
    cal["f_weight"] = cal.heldout_frequency * cal.n
    seed = cal.groupby(["method", "bin", "data_seed"])[["p_weight", "f_weight", "n"]].sum().reset_index()
    seed["forecast"] = seed.p_weight / seed.n
    seed["frequency"] = seed.f_weight / seed.n
    rows = []
    for (method, bucket), group in seed.groupby(["method", "bin"]):
        interval = ci.summary(group.frequency.to_numpy())
        if interval["n_seeds"] == 1:
            interval.update(ci_low=np.nan, ci_high=np.nan)
        rows.append(dict(method=method, bin=bucket, forecast=group.forecast.mean(), votes=int(group.n.sum()),
                         **interval))
    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 6.0), layout="constrained", sharex=True, sharey=True)
    for ax, method in zip(axes.flat, METHODS):
        selected = table.loc[table.method == method].sort_values("forecast")
        curve = selected.loc[selected.n_seeds > 1]
        sparse = selected.loc[selected.n_seeds == 1]
        ax.plot([0, 1], [0, 1], "--", color="#8491a0", linewidth=1)
        ax.errorbar(curve.forecast, curve["mean"], yerr=errors(curve), marker="o",
                    color=COLORS[method], capsize=3, linewidth=1.1, markersize=4)
        if len(sparse):
            ax.scatter(sparse.forecast, sparse["mean"], s=26, marker="o", facecolors="none",
                       edgecolors=COLORS[method], label="One seed", zorder=3)
            ax.legend(frameon=False, loc="lower right", fontsize=8)
        ax.set(title=method, xlim=(-.04, 1.04), ylim=(-.04, 1.04), xticks=[0, .25, .5, .75, 1], yticks=[0, .25, .5, .75, 1])
        ax.set_aspect("equal")
    fig.supxlabel("Predicted probability of the finite-cloud event")
    fig.supylabel("Held-out cloud event frequency")
    save(fig, table, dst, "09_probability_calibration")


def families_plot(dist, cfg, ci, dst):
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3.4), layout="constrained")
    endpoints = [("distance_abs_bias", "Absolute bias"), ("distance_variance", "Variance"), ("distance_rmse", "RMSE")]
    tables = []
    for ax, (metric, title) in zip(axes, endpoints):
        table = summaries(dist, ["mechanism"], metric, ci).set_index("mechanism").reindex(cfg["mechanisms"])
        ax.errorbar(np.arange(len(table)), table["mean"], yerr=errors(table), color="#234f9c", fmt="o", capsize=3)
        ax.set_xticks(np.arange(len(table)), FAMILY_LABELS, rotation=25, ha="right", fontsize=8)
        ax.set(ylabel=title, ylim=(0, None))
        ax.grid(axis="y", color="#dbe1e9")
        tables.append(table.reset_index().assign(metric=metric))
    save(fig, pd.concat(tables, ignore_index=True), dst, "10_family_error_comparison")


def main():
    cfg = config("factorial")
    destination = OUT / "figures"
    destination.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True, "pdf.fonttype": 42,
                         "axes.titleweight": "semibold", "lines.linewidth": 1.55})
    ci, src = SeedIntervals(cfg), OUT / "factorial"
    dist = pd.read_csv(src / "distance_by_seed.csv")
    gap = pd.read_csv(src / "gaps_by_seed.csv")
    cal = pd.read_csv(src / "calibration_by_seed.csv")
    m_top, r_top = max(cfg["M"]), max(cfg["R"])
    gap = gap.loc[(gap["M"] == m_top) & (gap["R"] == r_top)]
    cal = cal.loc[(cal["M"] == m_top) & (cal["R"] == r_top)]
    for prefix, factor, other, color in ((1, "M", "R", "#234f9c"), (3, "R", "M", "#248179")):
        for i, (endpoint, title) in enumerate((("distance_bias", "Signed distance bias"),
                                              ("distance_variance", "Distance variance"))):
            axis_plot(dist, cfg, ci, destination, f"{i + prefix:02d}_{factor}_{endpoint}", factor, other,
                      endpoint, title, color)
    for i, endpoint, title, cmap, decimals in (
        (5, "distance_mse", "Distance MSE", "magma", 4),
        (6, "spearman", "Spearman correlation", "viridis", 3),
        (7, "pairwise_accuracy", "Pairwise ranking accuracy", "viridis", 3),
    ):
        heatmap(dist, cfg, ci, destination, f"{i:02d}_MR_{endpoint}", endpoint, title, cmap, decimals)
    gap_plot(gap, ci, destination)
    calibration_plot(cal, ci, destination)
    families_plot(dist.loc[(dist["M"] == m_top) & (dist["R"] == r_top)], cfg, ci, destination)


if __name__ == "__main__":
    main()
