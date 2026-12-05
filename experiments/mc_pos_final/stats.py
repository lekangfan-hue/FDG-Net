"""Paired seed-level inference, including exhaustive sign-flip tests."""

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from fdgnet.ucogl.statistics import holm_adjust


def exact_sign_flip(values):
    a = np.asarray(values, dtype=float)
    sums = np.array([0.0])
    for value in a:
        sums = np.concatenate([sums + value, sums - value])
    return float(np.mean(np.abs(sums) >= abs(a.sum()) - 1e-12))


def paired(panel, n_boot=5000, seed=31001):
    """Rows are independent data seeds and columns are paired training replicates."""
    panel = np.asarray(panel, dtype=float)
    n, t = panel.shape
    if n < 2 or not np.isfinite(panel).all():
        raise ValueError("A finite complete panel needs at least two independent data seeds")
    cluster = panel.mean(axis=1)
    rng = np.random.default_rng(seed)
    outer = rng.integers(n, size=(n_boot, n, 1))
    inner = rng.integers(t, size=(n_boot, n, t))
    boot = panel[outer, inner].mean(axis=(1, 2))
    low, high = np.quantile(boot, [0.025, 0.975])
    sd = float(cluster.std(ddof=1))
    return {
        "n_data_seeds": n, "n_train_seeds": t, "difference": float(cluster.mean()),
        "sd_cluster": sd, "ci_low": float(low), "ci_high": float(high),
        "p_paired_t": float(ttest_1samp(cluster, 0).pvalue) if sd else (0.0 if cluster[0] else 1.0),
        "p_sign_flip": exact_sign_flip(cluster),
        "effect_dz": float(cluster.mean() / sd) if sd else None,
    }, boot


def holm_by(frame, keys):
    frame = frame.copy()
    for _, row in frame.groupby(keys):
        for col in ("p_paired_t", "p_sign_flip"):
            frame.loc[row.index, col + "_holm"] = holm_adjust(row[col].tolist())
    return frame


def pivot_panel(frame, value):
    return frame.pivot(index="data_seed", columns="train_seed", values=value).sort_index().to_numpy()


def table(frame, columns):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in frame[columns].itertuples(index=False, name=None):
        cells = []
        for column, value in zip(columns, row):
            if isinstance(value, float):
                cells.append(f"{value:.2e}" if column.startswith("p_") and value < 1e-4 else f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
