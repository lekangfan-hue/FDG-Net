"""Phase C Runner: 7-Combination FDAR Loss Ablation (L1-L7, 10 Seeds) + Log-Scale Lambda Sensitivity."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from fdgnet.utils.config import PROJECT_ROOT, load_yaml, merge_configs
from fdgnet.utils.logger import setup_logger
from fdgnet.v2.data import get_or_build_v2_bundle
from fdgnet.v2_1.losses import LOSS_ABLATION_SPECS
from fdgnet.v2_1.metrics import (
    hierarchical_bootstrap_group_metric,
    hierarchical_bootstrap_pooled_spearman,
)
from fdgnet.v2_1.training import load_group_pair_tables, run_v2_1_model


def main() -> None:
    base = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    conf = load_yaml(PROJECT_ROOT / "configs/v2_1/confirmatory.yaml")
    c_cfg = load_yaml(PROJECT_ROOT / "configs/v2_1/loss_ablation.yaml")
    cfg = merge_configs(merge_configs(base, conf), c_cfg)

    logger = setup_logger("v2_1_phase_c_loss", PROJECT_ROOT / "outputs/v2_1/logs/phase_c_loss_ablation.log")
    t0 = time.time()

    out_root = PROJECT_ROOT / cfg["project"]["output_dir"]
    report_dir = PROJECT_ROOT / cfg["project"]["report_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    exp = cfg["experiment"]
    mechanisms: List[str] = list(exp["mechanisms"])
    mode = str(exp["dependency_mode"])
    variants: List[str] = list(exp["ablation_variants"])
    seeds: List[int] = [int(s) for s in exp["seeds"]]
    norm_scales = bool(exp.get("normalize_scales", True))
    cache_dir = PROJECT_ROOT / cfg["project"]["cache_dir"]

    rows: List[Dict[str, Any]] = []
    sens_rows: List[Dict[str, Any]] = []

    for mech in mechanisms:
        bundles = {
            s: get_or_build_v2_bundle(cfg, mechanism=mech, dependency_mode=mode, seed=s, cache_dir=cache_dir)
            for s in seeds
        }

        # 1. Seven combinations L1-L7 across 10 seeds
        for vname in variants:
            w = dict(LOSS_ABLATION_SPECS[vname])
            w["normalize_scales"] = norm_scales
            runs, tabs = [], []
            for s in seeds:
                rdir = out_root / mech / vname / f"seed_{s}"
                res = run_v2_1_model(bundles[s], cfg, "fdar_dgce", "full", s, rdir, loss_override=w, resume=True)
                runs.append(res)
                tabs.append(load_group_pair_tables(rdir / "test_group_pairs.npz"))

            h_sp = hierarchical_bootstrap_pooled_spearman(tabs, repetitions=2000, seed=42)
            h_p3 = hierarchical_bootstrap_group_metric(
                [{int(g): float(v) for g, v in r["test"]["per_group"]["within_c_precision@3"].items()} for r in runs],
                repetitions=2000,
                seed=43,
            )
            h_lw3 = hierarchical_bootstrap_group_metric(
                [{int(g): float(v) for g, v in r["test"]["per_group"]["within_c_local_w1@3"].items()} for r in runs],
                repetitions=2000,
                seed=44,
            )
            t_r2 = float(np.nanmean([r["test"].get("desc_temporal_r2", float("nan")) for r in runs]))
            c_r2 = float(np.nanmean([r["test"].get("desc_coupling_r2", float("nan")) for r in runs]))
            rows.append(
                {
                    "mechanism": mech,
                    "variant": vname,
                    "lambda_token": w["lambda_token"],
                    "lambda_rank": w["lambda_rank"],
                    "lambda_dist": w["lambda_dist"],
                    "n_seeds": len(seeds),
                    "pooled_within_c_point": h_sp["point"],
                    "pooled_within_c_ci_low": h_sp["ci_low"],
                    "pooled_within_c_ci_high": h_sp["ci_high"],
                    "within_c_p3": h_p3["point"],
                    "within_c_lw1_3": h_lw3["point"],
                    "desc_temporal_r2": t_r2,
                    "desc_coupling_r2": c_r2,
                }
            )
            logger.info(
                "LossAbl [%s | %-15s] PooledWithinC=%.4f [%.4f, %.4f] P@3=%.4f LW1@3=%.4f TempR2=%.3f CoupR2=%.3f",
                mech,
                vname,
                h_sp["point"],
                h_sp["ci_low"],
                h_sp["ci_high"],
                h_p3["point"],
                h_lw3["point"],
                t_r2,
                c_r2,
            )

        # 2. Log-scale sensitivity sweep over lambda_rank & lambda_dist (validation-reported, 3 seeds)
        s_seeds = [int(s) for s in exp["sensitivity_seeds"]]
        for param_name in ("lambda_rank", "lambda_dist"):
            for lval in exp["lambda_grid"]:
                w = {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.2, "normalize_scales": norm_scales}
                w[param_name] = float(lval)
                val_sps, test_sps = [], []
                for s in s_seeds:
                    rdir = out_root / "sensitivity" / mech / f"{param_name}_{lval}" / f"seed_{s}"
                    res = run_v2_1_model(bundles[s], cfg, "fdar_dgce", "full", s, rdir, loss_override=w, resume=True)
                    val_sps.append(float(res["validation"]["pooled_within_c_spearman"]))
                    test_sps.append(float(res["test"]["pooled_within_c_spearman"]))
                sens_rows.append(
                    {
                        "mechanism": mech,
                        "swept_param": param_name,
                        "lambda_value": float(lval),
                        "val_pooled_within_c_mean": float(np.nanmean(val_sps)),
                        "val_pooled_within_c_std": float(np.nanstd(val_sps, ddof=1)),
                        "test_pooled_within_c_mean": float(np.nanmean(test_sps)),
                    }
                )

    df = pd.DataFrame(rows)
    sens_df = pd.DataFrame(sens_rows)
    df.to_csv(report_dir / "loss_ablation.csv", index=False)
    sens_df.to_csv(report_dir / "loss_sensitivity.csv", index=False)
    with open(out_root / "phase_c_loss_summary.json", "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": round(time.time() - t0, 2), "ablation": rows, "sensitivity": sens_rows}, f, indent=2)

    lines = [
        f"| {r['mechanism']} | `{r['variant']}` | {r['lambda_token']:.1f}/{r['lambda_rank']:.1f}/{r['lambda_dist']:.1f} | "
        f"{r['pooled_within_c_point']:.4f} [{r['pooled_within_c_ci_low']:.4f}, {r['pooled_within_c_ci_high']:.4f}] | "
        f"{r['within_c_p3']:.4f} | {r['within_c_lw1_3']:.4f} | {r['desc_temporal_r2']:.3f} / {r['desc_coupling_r2']:.3f} |"
        for r in rows
    ]
    slines = [
        f"| {r['mechanism']} | `{r['swept_param']}` | {r['lambda_value']:g} | {r['val_pooled_within_c_mean']:.4f} ± {r['val_pooled_within_c_std']:.4f} | {r['test_pooled_within_c_mean']:.4f} |"
        for r in sens_rows
    ]
    md = f"""# Phase C — FDAR Seven-Combination Loss Ablation & Sensitivity Report

All seven loss combinations (`L1`–`L7`) are evaluated under **initial-scale normalization** (`normalize_scales=True`) across **10 confirmatory seeds** (`42..902`) under `joint` mode on `temporal` and `coupling`.

## 1. Seven Loss Combinations (L1–L7, 10 Seeds)

| Mechanism | Variant | $\\lambda_t / \\lambda_r / \\lambda_d$ | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ | Temp / Coup $R^2$ |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(lines)}

## 2. Log-Scale Weight Sensitivity ($\\lambda \\in \\{{10^{{-3}}, 10^{{-2}}, 10^{{-1}}, 1, 10\\}}$, 3 Seeds, Validation-Monitored)

| Mechanism | Parameter | Value | Val Pooled Within-C ρ | Test Pooled Within-C ρ |
|---|---|---:|---:|---:|
{chr(10).join(slines)}
"""
    (report_dir / "loss_ablation.md").write_text(md.strip() + "\n", encoding="utf-8")
    logger.info("Phase C loss ablation finished in %.2fs", time.time() - t0)


if __name__ == "__main__":
    main()
