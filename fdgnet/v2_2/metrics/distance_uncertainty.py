"""Phase 1: Finite-sample distance uncertainty, ranking stability, SNR, Top-K overlap, and M_90 estimation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau, spearmanr


def safe_spearman(x: np.ndarray, y: np.ndarray, min_unique_frac: float = 0.05) -> float:
    """Compute Spearman rank correlation, returning NaN when arrays are degenerate or excessively tied."""
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 4:
        return float("nan")
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    if len(np.unique(np.round(a, 10))) / a.size < min_unique_frac:
        return float("nan")
    if len(np.unique(np.round(b, 10))) / b.size < min_unique_frac:
        return float("nan")
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else float("nan")


def safe_kendall(x: np.ndarray, y: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 4 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    val = float(kendalltau(a, b).statistic)
    return val if np.isfinite(val) else float("nan")


def pairwise_ordering_accuracy(est: np.ndarray, ref: np.ndarray, margin_eps: float = 1e-9) -> float:
    """Fraction of pairs of anchor-pairs (p, q) whose relative ordering matches the reference."""
    e = np.asarray(est, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    r_diff = r[:, None] - r[None, :]
    e_diff = e[:, None] - e[None, :]
    valid = np.abs(r_diff) > margin_eps
    # Use strict upper triangle
    iu = np.triu_indices(r.size, k=1)
    v_mask = valid[iu]
    if not np.any(v_mask):
        return float("nan")
    agree = np.sign(e_diff[iu][v_mask]) == np.sign(r_diff[iu][v_mask])
    return float(np.mean(agree))


def top_k_overlap_and_jaccard(
    est_pairs: np.ndarray,
    ref_pairs: np.ndarray,
    n_anchors: int,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    k: int = 5,
) -> Tuple[float, float]:
    """Mean per-anchor Top-K nearest-neighbor overlap (Precision@K) and Jaccard index vs reference distances."""
    d_est = np.full((n_anchors, n_anchors), np.inf, dtype=np.float64)
    d_ref = np.full((n_anchors, n_anchors), np.inf, dtype=np.float64)
    d_est[pair_i, pair_j] = est_pairs
    d_est[pair_j, pair_i] = est_pairs
    d_ref[pair_i, pair_j] = ref_pairs
    d_ref[pair_j, pair_i] = ref_pairs

    k_eff = min(int(k), n_anchors - 1)
    overlaps, jaccards = [], []
    for a in range(n_anchors):
        # Skip if reference distances are degenerate (all equal)
        finite_ref = d_ref[a][np.isfinite(d_ref[a])]
        if np.std(finite_ref) < 1e-10:
            continue
        top_e = set(np.argsort(d_est[a])[:k_eff].tolist())
        top_r = set(np.argsort(d_ref[a])[:k_eff].tolist())
        inter = len(top_e.intersection(top_r))
        union = len(top_e.union(top_r))
        overlaps.append(inter / float(k_eff))
        jaccards.append(inter / float(max(union, 1)))
    if not overlaps:
        return float("nan"), float("nan")
    return float(np.mean(overlaps)), float(np.mean(jaccards))


def summarize_mc_repetitions(
    rep_distances: np.ndarray,
    ref_distances: np.ndarray,
    n_anchors: int,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    ref_is_stable: bool = True,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Compute full Phase 1 metrics from [R, P] repeated MC distance estimates vs reference [P].

    If `ref_is_stable` is False (reference ranking itself failed self-convergence), outputs NaN for
    reference-dependent ranking metrics rather than fabricating misleading correlations.
    """
    reps = np.asarray(rep_distances, dtype=np.float64)  # [R, P]
    ref = np.asarray(ref_distances, dtype=np.float64)   # [P]
    R, P = reps.shape

    pair_mean = reps.mean(axis=0)
    pair_std = reps.std(axis=0, ddof=1) if R > 1 else np.zeros(P, dtype=np.float64)

    # Signal-to-Noise Ratio: between-pair signal spread / RMS within-pair MC repeat noise
    signal_std = float(np.std(pair_mean))
    noise_rms = float(np.sqrt(np.mean(pair_std**2)))
    snr = float(signal_std / max(noise_rms, 1e-12)) if noise_rms > 0 else float("nan")

    # Inter-replicate Spearman stability (does not require external reference)
    inter_rep_rhos = []
    for r in range(R - 1):
        val = safe_spearman(reps[r], reps[r + 1])
        if np.isfinite(val):
            inter_rep_rhos.append(val)
    inter_rep_spearman = float(np.mean(inter_rep_rhos)) if inter_rep_rhos else float("nan")

    if not ref_is_stable:
        return {
            "n_reps": int(R),
            "spearman_mean": float("nan"),
            "spearman_ci_low": float("nan"),
            "spearman_ci_high": float("nan"),
            "kendall_mean": float("nan"),
            "pairwise_order_acc": float("nan"),
            "topk_overlap": float("nan"),
            "topk_jaccard": float("nan"),
            "rel_dist_error": float("nan"),
            "distance_snr": snr,
            "mc_repeat_std_mean": float(np.mean(pair_std)),
            "inter_rep_spearman": inter_rep_spearman,
            "ref_stable": False,
        }

    sp_list, kd_list, poa_list, ov_list, jac_list, rde_list = [], [], [], [], [], []
    ref_scale = max(float(np.mean(np.abs(ref))), 1e-8)
    for r in range(R):
        est = reps[r]
        sp_list.append(safe_spearman(est, ref))
        kd_list.append(safe_kendall(est, ref))
        poa_list.append(pairwise_ordering_accuracy(est, ref))
        ov, jac = top_k_overlap_and_jaccard(est, ref, n_anchors=n_anchors, pair_i=pair_i, pair_j=pair_j, k=top_k)
        ov_list.append(ov)
        jac_list.append(jac)
        rde_list.append(float(np.mean(np.abs(est - ref)) / ref_scale))

    sp_arr = np.array([v for v in sp_list if np.isfinite(v)], dtype=np.float64)
    return {
        "n_reps": int(R),
        "spearman_mean": float(np.mean(sp_arr)) if sp_arr.size else float("nan"),
        "spearman_ci_low": float(np.quantile(sp_arr, 0.025)) if sp_arr.size else float("nan"),
        "spearman_ci_high": float(np.quantile(sp_arr, 0.975)) if sp_arr.size else float("nan"),
        "kendall_mean": float(np.nanmean(kd_list)),
        "pairwise_order_acc": float(np.nanmean(poa_list)),
        "topk_overlap": float(np.nanmean(ov_list)),
        "topk_jaccard": float(np.nanmean(jac_list)),
        "rel_dist_error": float(np.nanmean(rde_list)),
        "distance_snr": snr,
        "mc_repeat_std_mean": float(np.mean(pair_std)),
        "inter_rep_spearman": inter_rep_spearman,
        "ref_stable": True,
    }


def compute_m90_threshold(mc_sizes: Sequence[int], spearmans: Sequence[float], threshold: float = 0.90) -> Optional[int]:
    """Return M_90 = min{M: rho(M) >= 0.90 AND the next consecutive M also satisfies rho >= 0.90}, else None."""
    pairs = sorted(zip(mc_sizes, spearmans), key=lambda x: x[0])
    for i in range(len(pairs) - 1):
        m_cur, r_cur = pairs[i]
        _, r_next = pairs[i + 1]
        if np.isfinite(r_cur) and np.isfinite(r_next) and r_cur >= threshold and r_next >= threshold:
            return int(m_cur)
    return None
