"""Tabulate descriptive gains and defined-risk denominators, without extra tests."""
import pandas as pd
from .base import AGG, write_csv


def report():
    keys = ["M", "R", "mechanism", "stratum"]
    data = pd.read_csv(AGG / "boundary_seed.csv")
    paired = data.pivot(index=keys + ["seed"], columns="method", values="accuracy")
    native = data[data.method == "M8"].set_index(keys + ["seed"]).copy()
    native["gain"] = paired.M8 - paired.M2
    assert native.index.is_unique and native.gain.notna().all()
    native["mean_M2"] = paired.M2
    grouped = native.groupby(level=keys)
    stats = grouped[["accuracy", "mean_M2", "gain", "rer", "auroc", "aurc",
                     "z_auc", "ncr", "ndr", "net"]].mean()
    stats["gain_sd"] = grouped.gain.std()
    stats["seeds"] = grouped.size()
    for k in ["auroc", "ncr", "ndr"]:
        stats[k + "_seeds"] = grouped[k].count()
    for k in ("n", "errors"):
        stats[k] = grouped[k].sum()
    all_seeds = stats.xs(("all", "all"), level=["mechanism", "stratum"])
    assert len(all_seeds) == 9 and (all_seeds.seeds == 30).all()
    assert (all_seeds.n == 100800).all()
    assert all_seeds.loc[(32, 32), "errors"] == 3148
    write_csv(AGG / "stratum_gains.csv", stats.reset_index())


if __name__ == "__main__":
    report()
