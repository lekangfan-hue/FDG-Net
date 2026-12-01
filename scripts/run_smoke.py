"""Smoke Test script: verifies Phase 0-4 pipeline end-to-end across all 5 generators and 4 methods."""

from __future__ import annotations

import json
from pathlib import Path
import time

from fdgnet.oracle import get_or_build_oracle_bundle
from fdgnet.training import (
    evaluate_raw_euclidean,
    train_fdar_dgce,
    train_mse_encoder,
    train_ssl_encoder,
)
from fdgnet.utils.config import PROJECT_ROOT, load_config
from fdgnet.utils.logger import setup_logger


def main() -> None:
    logger = setup_logger("smoke", PROJECT_ROOT / "outputs/logs/smoke_test.log")
    t0 = time.time()
    out_root = PROJECT_ROOT / "outputs/metrics/smoke"
    out_root.mkdir(parents=True, exist_ok=True)

    generators = [
        "gaussian_var",
        "student_var",
        "mixture_var",
        "var_garch",
        "regime_switching_var",
    ]
    summary = {}

    for gen in generators:
        cfg = load_config(generator=gen, experiment="smoke")
        bundle = get_or_build_oracle_bundle(cfg)
        gen_dir = out_root / gen

        res_raw = evaluate_raw_euclidean(bundle, cfg, gen_dir / "raw_euclidean")
        res_mse = train_mse_encoder(bundle, cfg, gen_dir / "mse_encoder", seed=42)
        res_ssl = train_ssl_encoder(bundle, cfg, gen_dir / "ssl_encoder", seed=42)
        res_fdar = train_fdar_dgce(bundle, cfg, gen_dir / "fdar_dgce", seed=42)

        summary[gen] = {
            "raw_spearman": round(res_raw["test"]["spearman"], 4),
            "mse_spearman": round(res_mse["test"]["spearman"], 4),
            "ssl_spearman": round(res_ssl["test"]["spearman"], 4),
            "fdar_spearman": round(res_fdar["test"]["spearman"], 4),
            "fdar_local_w1": round(res_fdar["test"]["local_w1@10"], 4),
            "oracle_local_w1": round(res_fdar["test"]["oracle_local_w1@10"], 4),
        }
        logger.info("Smoke [%s]: %s", gen, summary[gen])

    elapsed = round(time.time() - t0, 2)
    payload = {"elapsed_sec": elapsed, "results": summary}
    with open(out_root / "smoke_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Smoke test completed cleanly in %.2fs", elapsed)


if __name__ == "__main__":
    main()
