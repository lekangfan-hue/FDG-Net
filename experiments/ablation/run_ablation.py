"""Phase 4C: Token (DGCE-1..4) and Loss (FDAR-1..4) Ablation Experiments (Section 6.3)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from fdgnet.metrics import paired_bootstrap_ci
from fdgnet.oracle import get_or_build_oracle_bundle
from fdgnet.training import train_fdar_dgce
from fdgnet.utils.config import PROJECT_ROOT, load_config
from fdgnet.utils.logger import setup_logger


GENERATORS = ["mixture_var", "var_garch", "regime_switching_var"]
SEEDS = [42, 102, 202]

ABLATION_VARIANTS = {
    # Token ablations (full FDAR loss)
    "DGCE-1": {
        "model": {"active_tokens": ["location"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2},
    },
    "DGCE-2": {
        "model": {"active_tokens": ["location", "temporal"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2},
    },
    "DGCE-3": {
        "model": {"active_tokens": ["location", "temporal", "coupling"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2},
    },
    "DGCE-4": {
        "model": {"active_tokens": ["location", "temporal", "coupling", "tail_mode"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2},
    },
    # Loss ablations (all 4 tokens)
    "FDAR-1": {
        "model": {"active_tokens": ["location", "temporal", "coupling", "tail_mode"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 0.0, "lambda_dist": 0.0},
    },
    "FDAR-2": {
        "model": {"active_tokens": ["location", "temporal", "coupling", "tail_mode"]},
        "loss": {"lambda_token": 0.0, "lambda_rank": 1.0, "lambda_dist": 0.0},
    },
    "FDAR-3": {
        "model": {"active_tokens": ["location", "temporal", "coupling", "tail_mode"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.0},
    },
    "FDAR-4": {
        "model": {"active_tokens": ["location", "temporal", "coupling", "tail_mode"]},
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2},
    },
}


def main() -> None:
    logger = setup_logger("ablation", PROJECT_ROOT / "outputs/logs/ablation.log")
    t0 = time.time()
    out_root = PROJECT_ROOT / "outputs/metrics/ablation"
    out_root.mkdir(parents=True, exist_ok=True)

    runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        g: {v: [] for v in ABLATION_VARIANTS} for g in GENERATORS
    }

    for gen in GENERATORS:
        for seed in SEEDS:
            base_cfg = load_config(
                generator=gen,
                experiment="geometry_compare",
                overrides={"oracle": {"random_seed": seed}, "training": {"seed": seed}},
            )
            bundle = get_or_build_oracle_bundle(base_cfg)

            for variant_name, var_override in ABLATION_VARIANTS.items():
                cfg = load_config(
                    generator=gen,
                    experiment="geometry_compare",
                    overrides={
                        "oracle": {"random_seed": seed},
                        "training": {"seed": seed},
                        **var_override,
                    },
                )
                run_dir = out_root / gen / variant_name / f"seed_{seed}"
                res = train_fdar_dgce(bundle, cfg, run_dir, seed=seed)
                res["variant"] = variant_name
                runs[gen][variant_name].append(res)
                logger.info(
                    "Ablation [%s | %s | seed=%d] Spearman=%.4f P@10=%.4f LocalW1@10=%.4f DescMAE=%.4f",
                    gen,
                    variant_name,
                    seed,
                    res["test"]["spearman"],
                    res["test"]["precision@10"],
                    res["test"]["local_w1@10"],
                    res["test"].get("desc_overall_mae", float("nan")),
                )

    keys = [
        "spearman",
        "precision@5",
        "precision@10",
        "precision@20",
        "local_w1@10",
        "oracle_local_w1@10",
        "desc_overall_mae",
    ]
    aggregated: Dict[str, Dict[str, Any]] = {}
    for gen in GENERATORS:
        aggregated[gen] = {}
        for v in ABLATION_VARIANTS:
            aggregated[gen][v] = {}
            for k in keys:
                vals = [float(r["test"][k]) for r in runs[gen][v] if k in r["test"] and np.isfinite(r["test"][k])]
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=np.float64)
                m_v, lo, hi = paired_bootstrap_ci(arr, n_bootstrap=1000)
                aggregated[gen][v][k] = {
                    "mean": m_v,
                    "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }

    payload = {
        "generators": GENERATORS,
        "variants": list(ABLATION_VARIANTS.keys()),
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "aggregated": aggregated,
        "runs": runs,
    }
    with open(out_root / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Ablation experiments finished in %.2fs", payload["elapsed_sec"])


if __name__ == "__main__":
    main()
