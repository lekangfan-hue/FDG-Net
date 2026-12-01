"""Unified publication-quality Matplotlib/Seaborn visualization styling and save helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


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

GENERATOR_LABELS = {
    "gaussian_var": "Gaussian VAR",
    "student_var": "Student-t VAR",
    "mixture_var": "Mixture VAR",
    "var_garch": "VAR-GARCH",
    "regime_switching_var": "Regime-Switching VAR",
}


def apply_pub_style() -> None:
    """Configure consistent publication-quality typography and layout across all figures."""
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "figure.titlesize": 12,
            "figure.titleweight": "bold",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_figure(fig: plt.Figure, out_stem: Union[str, Path]) -> tuple[Path, Path]:
    """Save figure simultaneously as 300 DPI PNG and vector PDF."""
    stem = Path(out_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path
