"""Monte Carlo estimation error, Top-K neighbor consistency, and same-distribution null bias metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr


def pairwise_matrix_spearman(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    group_ids: np.ndarray | None = None,
) -> Tuple[float, float]:
    """Compute (global_spearman, within_condition_spearman) between two symmetric distance matrices."""
    n = mat_a.shape[0]
    triu = np.triu_indices(n, k=1)
    va = mat_a[triu]
    vb = mat_b[triu]
    g_rho = (
        float(spearmanr(va, vb).statistic)
        if (np.std(va) > 1e-12 and np.std(vb) > 1e-12)
        else float("nan")
    )

    if group_ids is None:
        return g_rho, float("nan")

    same = group_ids[triu[0]] == group_ids[triu[1]]
    wa = va[same]
    wb = vb[same]
    w_rho = (
        float(spearmanr(wa, wb).statistic)
        if (wa.size > 1 and np.std(wa) > 1e-12 and np.std(wb) > 1e-12)
        else float("nan")
    )
    return g_rho, w_rho


def topk_within_group_consistency(
    mat_est: np.ndarray,
    mat_ref: np.ndarray,
    group_ids: np.ndarray,
    k_values: Sequence[int] = (3, 5),
) -> Dict[str, float]:
    """Compute within-group Top-K Precision@K and Jaccard similarity between estimated and reference W1."""
    out: Dict[str, float] = {}
    unique_groups = np.unique(group_ids)

    for k in k_values:
        precs: List[float] = []
        jaccs: List[float] = []
        for g in unique_groups:
            idx = np.where(group_ids == g)[0]
            if len(idx) <= k:
                continue
            sub_e = mat_est[np.ix_(idx, idx)]
            sub_r = mat_ref[np.ix_(idx, idx)]
            for i in range(len(idx)):
                cand = [j for j in range(len(idx)) if j != i]
                top_e = set(cand[j] for j in np.argsort(sub_e[i, cand])[:k])
                top_r = set(cand[j] for j in np.argsort(sub_r[i, cand])[:k])
                inter = len(top_e.intersection(top_r))
                union = len(top_e.union(top_r))
                precs.append(inter / float(k))
                jaccs.append(inter / max(float(union), 1.0))
        out[f"precision@{k}"] = float(np.mean(precs)) if precs else float("nan")
        out[f"jaccard@{k}"] = float(np.mean(jaccs)) if jaccs else float("nan")
    return out


def mc_repeat_summary(matrices: Sequence[np.ndarray], group_ids: np.ndarray) -> Dict[str, float]:
    """Summarize repeat-to-repeat Spearman, pairwise W1 mean/std, and Top-K stability across R repeats."""
    r = len(matrices)
    n = matrices[0].shape[0]
    triu = np.triu_indices(n, k=1)
    same = group_ids[triu[0]] == group_ids[triu[1]]

    stacked = np.stack([m[triu] for m in matrices], axis=0)  # [R, n_pairs]
    pair_means = stacked.mean(axis=0)
    pair_stds = stacked.std(axis=0, ddof=1) if r > 1 else np.zeros_like(pair_means)

    within_means = pair_means[same]
    within_stds = pair_stds[same]

    g_rhos, w_rhos, p3s, j3s, p5s, j5s = [], [], [], [], [], []
    for i in range(r):
        for j in range(i + 1, r):
            gr, wr = pairwise_matrix_spearman(matrices[i], matrices[j], group_ids)
            if np.isfinite(gr):
                g_rhos.append(gr)
            if np.isfinite(wr):
                w_rhos.append(wr)
            cons = topk_within_group_consistency(matrices[i], matrices[j], group_ids, k_values=(3, 5))
            p3s.append(cons["precision@3"])
            j3s.append(cons["jaccard@3"])
            p5s.append(cons["precision@5"])
            j5s.append(cons["jaccard@5"])

    # Signal-to-noise ratio of within-group W1: spatial std across distinct pairs / mean MC repeat std
    signal_std = float(np.std(within_means)) if within_means.size > 1 else 0.0
    noise_std = float(np.mean(within_stds)) if within_stds.size > 0 else 1e-8
    snr = signal_std / max(noise_std, 1e-8)

    return {
        "repeat_global_spearman_mean": float(np.mean(g_rhos)) if g_rhos else float("nan"),
        "repeat_global_spearman_std": float(np.std(g_rhos, ddof=1)) if len(g_rhos) > 1 else 0.0,
        "repeat_within_c_spearman_mean": float(np.mean(w_rhos)) if w_rhos else float("nan"),
        "repeat_within_c_spearman_std": float(np.std(w_rhos, ddof=1)) if len(w_rhos) > 1 else 0.0,
        "repeat_precision@3": float(np.mean(p3s)) if p3s else float("nan"),
        "repeat_jaccard@3": float(np.mean(j3s)) if j3s else float("nan"),
        "repeat_precision@5": float(np.mean(p5s)) if p5s else float("nan"),
        "repeat_jaccard@5": float(np.mean(j5s)) if j5s else float("nan"),
        "pairwise_w1_mean": float(np.mean(pair_means)),
        "pairwise_w1_repeat_std_mean": float(np.mean(pair_stds)),
        "within_c_w1_mean": float(np.mean(within_means)) if within_means.size else float("nan"),
        "within_c_w1_signal_std": signal_std,
        "within_c_w1_mc_noise_std": noise_std,
        "within_c_w1_snr": float(snr),
    }
