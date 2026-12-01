"""Phase 1: Build Oracle caches for all 5 generators, verify MC convergence and Sinkhorn accuracy."""

from __future__ import annotations

import json
import time
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr

from fdgnet.data import build_generator
from fdgnet.oracle import (
    OracleConditionalSampler,
    compute_pairwise_w1_matrix,
    get_or_build_oracle_bundle,
)
from fdgnet.utils.config import PROJECT_ROOT, load_config
from fdgnet.utils.logger import setup_logger


GENERATORS = [
    "gaussian_var",
    "student_var",
    "mixture_var",
    "var_garch",
    "regime_switching_var",
]


def benchmark_mc_convergence(
    gen_name: str,
    seed: int = 42,
    n_anchors: int = 48,
    mc_list: List[int] = (32, 64, 128),
    ref_mc: int = 256,
) -> Dict[str, object]:
    """Measure empirical W1 stability across M in {32, 64, 128} vs a M=256 reference and across repeats."""
    cfg = load_config(generator=gen_name)
    gen = build_generator(cfg)
    sampler = OracleConditionalSampler(gen)

    ctx = sampler.sample_history_contexts(n_anchors, split="test", seed=seed + 500)
    scales = np.maximum(ctx.future.std(axis=(0, 1)), 1e-6)

    ref_samples = sampler.sample_batch_futures(ctx, n_mc=ref_mc, base_seed=seed + 900001)
    ref_w1 = compute_pairwise_w1_matrix(ref_samples, scales=scales, method="exact_lsa")
    triu = np.triu_indices(n_anchors, k=1)
    ref_vec = ref_w1[triu]

    out: Dict[str, object] = {}
    for m in mc_list:
        s1 = sampler.sample_batch_futures(ctx, n_mc=m, base_seed=seed + 100000 + m * 17)
        s2 = sampler.sample_batch_futures(ctx, n_mc=m, base_seed=seed + 200000 + m * 17)
        w1_1 = compute_pairwise_w1_matrix(s1, scales=scales, method="exact_lsa")[triu]
        w1_2 = compute_pairwise_w1_matrix(s2, scales=scales, method="exact_lsa")[triu]

        rho_ref = float(spearmanr(w1_1, ref_vec).statistic)
        rho_rep = float(spearmanr(w1_1, w1_2).statistic)
        rel_mae_ref = float(np.mean(np.abs(w1_1 - ref_vec)) / (np.mean(ref_vec) + 1e-8))
        rel_mae_rep = float(np.mean(np.abs(w1_1 - w1_2)) / (np.mean(w1_1) + 1e-8))
        out[str(m)] = {
            "spearman_vs_ref256": rho_ref,
            "spearman_repeat_stability": rho_rep,
            "rel_mae_vs_ref256": rel_mae_ref,
            "rel_mae_repeat": rel_mae_rep,
            "mean_w1": float(np.mean(w1_1)),
            "std_w1": float(np.std(w1_1)),
        }
    return out


def benchmark_sinkhorn_vs_exact(
    mc_samples: np.ndarray,
    scales: np.ndarray,
    n_sub: int = 40,
    sinkhorn_reg: float = 0.05,
) -> Dict[str, float]:
    """Compare exact linear_sum_assignment W1 vs Sinkhorn W1 on a subset of anchors."""
    sub = mc_samples[:n_sub]
    w1_exact = compute_pairwise_w1_matrix(sub, scales=scales, method="exact_lsa")
    w1_sink = compute_pairwise_w1_matrix(
        sub, scales=scales, method="sinkhorn", sinkhorn_reg=sinkhorn_reg
    )
    triu = np.triu_indices(n_sub, k=1)
    v_ex = w1_exact[triu]
    v_sk = w1_sink[triu]
    return {
        "spearman": float(spearmanr(v_ex, v_sk).statistic),
        "mae": float(np.mean(np.abs(v_ex - v_sk))),
        "rel_bias": float((np.mean(v_sk) - np.mean(v_ex)) / (np.mean(v_ex) + 1e-8)),
    }


def main() -> None:
    logger = setup_logger("phase1_oracle", PROJECT_ROOT / "outputs/logs/phase1_oracle.log")
    t0 = time.time()
    seeds = [42, 102, 202]
    results: Dict[str, object] = {
        "generators": {},
        "mc_convergence": {},
        "sinkhorn_vs_exact": {},
    }

    for gen_name in GENERATORS:
        gen_stats = []
        for s in seeds:
            t_s = time.time()
            cfg = load_config(
                generator=gen_name,
                experiment="geometry_compare",
                overrides={"oracle": {"random_seed": s}, "training": {"seed": s}},
            )
            bundle = get_or_build_oracle_bundle(cfg)
            triu = np.triu_indices(bundle.test.w1_matrix.shape[0], k=1)
            w1_test = bundle.test.w1_matrix[triu]
            gen_stats.append(
                {
                    "seed": s,
                    "cache_key": bundle.cache_key,
                    "cache_path": str(bundle.cache_path),
                    "build_sec": round(time.time() - t_s, 2),
                    "train_anchors": int(bundle.train.history_raw.shape[0]),
                    "val_anchors": int(bundle.validation.history_raw.shape[0]),
                    "test_anchors": int(bundle.test.history_raw.shape[0]),
                    "mc_samples": int(bundle.train.mc_futures_w1.shape[1]),
                    "descriptor_dims": bundle.metadata["descriptor_dims"],
                    "w1_norm_factor": float(bundle.w1_norm_factor),
                    "test_w1_mean": float(np.mean(w1_test)),
                    "test_w1_std": float(np.std(w1_test)),
                    "test_w1_min": float(np.min(w1_test)),
                    "test_w1_max": float(np.max(w1_test)),
                }
            )
            logger.info(
                "Oracle [%s | seed=%d] key=%s built in %.2fs | test W1 mean=%.4f std=%.4f",
                gen_name,
                s,
                bundle.cache_key,
                gen_stats[-1]["build_sec"],
                gen_stats[-1]["test_w1_mean"],
                gen_stats[-1]["test_w1_std"],
            )

            if s == seeds[0]:
                results["sinkhorn_vs_exact"][gen_name] = benchmark_sinkhorn_vs_exact(
                    bundle.test.mc_futures_w1, bundle.w1_scales
                )
                logger.info(
                    "Sinkhorn vs Exact [%s]: %s", gen_name, results["sinkhorn_vs_exact"][gen_name]
                )

        results["generators"][gen_name] = gen_stats
        results["mc_convergence"][gen_name] = benchmark_mc_convergence(gen_name, seed=42)
        logger.info("MC convergence [%s]: %s", gen_name, results["mc_convergence"][gen_name])

    results["total_elapsed_sec"] = round(time.time() - t0, 2)
    out_path = PROJECT_ROOT / "outputs/metrics/phase1_oracle_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Phase 1 Oracle generation finished in %.2fs -> %s", results["total_elapsed_sec"], out_path)


if __name__ == "__main__":
    main()
