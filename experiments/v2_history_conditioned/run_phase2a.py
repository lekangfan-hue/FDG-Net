"""Phase 2A Runner: Temporal mechanism across 3 dependency modes x 6 input ablations x 3 seeds + baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.utils.logger import setup_logger
from fdgnet.v2.data import get_or_build_v2_bundle
from fdgnet.v2.oracle import validate_condition_only_analytic_w1, validate_mechanism_statistics
from fdgnet.v2.training import (
    aggregate_seed_runs,
    compute_paired_ablation_comparison,
    load_v2_config,
    run_single_v2_experiment,
)


def _flatten_per_seed_row(r: Dict[str, Any]) -> Dict[str, Any]:
    t = r["test"]
    return {
        "mechanism": r["mechanism"],
        "dependency_mode": r["dependency_mode"],
        "method": r["method"],
        "ablation": r["ablation"],
        "seed": r["seed"],
        "global_spearman": t.get("global_spearman", float("nan")),
        "global_degenerate": t.get("global_degenerate", False),
        "within_c_spearman": t.get("within_c_spearman", float("nan")),
        "within_c_group_mean_spearman": t.get("within_c_group_mean_spearman", float("nan")),
        "within_c_degenerate": t.get("within_c_degenerate", False),
        "within_c_degenerate_reason": t.get("within_c_degenerate_reason", ""),
        "within_c_precision@1": t.get("within_c_precision@1", float("nan")),
        "within_c_precision@3": t.get("within_c_precision@3", float("nan")),
        "within_c_precision@5": t.get("within_c_precision@5", float("nan")),
        "within_c_local_w1@3": t.get("within_c_local_w1@3", float("nan")),
        "within_c_local_w1@5": t.get("within_c_local_w1@5", float("nan")),
        "oracle_within_c_local_w1@3": t.get("oracle_within_c_local_w1@3", float("nan")),
        "oracle_within_c_local_w1@5": t.get("oracle_within_c_local_w1@5", float("nan")),
        "desc_location_mae": t.get("desc_location_mae", float("nan")),
        "desc_temporal_mae": t.get("desc_temporal_mae", float("nan")),
        "desc_coupling_mae": t.get("desc_coupling_mae", float("nan")),
        "desc_tail_mode_mae": t.get("desc_tail_mode_mae", float("nan")),
        "desc_location_r2": t.get("desc_location_r2", float("nan")),
        "desc_temporal_r2": t.get("desc_temporal_r2", float("nan")),
        "desc_coupling_r2": t.get("desc_coupling_r2", float("nan")),
        "desc_tail_mode_r2": t.get("desc_tail_mode_r2", float("nan")),
        "best_epoch": r.get("best_epoch", 0),
        "cache_key": r.get("cache_key", ""),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run small fast smoke test")
    parser.add_argument("--config", type=str, default=None, help="Override config YAML path")
    parser.add_argument("--no-resume", action="store_true", help="Re-run even if metrics.json exists")
    args = parser.parse_args()

    cfg_path = (
        Path(args.config)
        if args.config
        else PROJECT_ROOT / ("configs/v2/smoke_test.yaml" if args.smoke else "configs/v2/phase2a_temporal.yaml")
    )
    cfg = load_v2_config(cfg_path)
    tag = "smoke" if args.smoke else "phase2a"
    log_path = PROJECT_ROOT / f"outputs/v2_history_conditioned/logs/run_{tag}.log"
    logger = setup_logger(f"v2_{tag}", log_path)

    t0 = time.time()
    out_root = PROJECT_ROOT / cfg["project"]["output_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    report_metrics_dir = PROJECT_ROOT / "reports/v2_history_conditioned/metrics"
    report_metrics_dir.mkdir(parents=True, exist_ok=True)

    exp = cfg["experiment"]
    mechanism = exp.get("mechanism", "temporal")
    modes: List[str] = list(exp["modes"])
    ablations: List[str] = list(exp["ablations"])
    seeds: List[int] = [int(s) for s in exp["seeds"]]
    baseline_methods: List[str] = list(exp.get("baseline_methods", ["raw_euclidean", "mse_encoder", "ssl_encoder"]))
    baseline_ablations: List[str] = list(exp.get("baseline_ablations", ["full"]))
    boot_reps = int(cfg.get("bootstrap", {}).get("repetitions", 1000))
    conf_lvl = float(cfg.get("bootstrap", {}).get("confidence_level", 0.95))
    resume = not args.no_resume

    logger.info(
        "Starting Phase 2A (%s): mechanism=%s modes=%s ablations=%d seeds=%s",
        tag,
        mechanism,
        modes,
        len(ablations),
        seeds,
    )

    # 1. Pre-build Oracle bundles & collect Posterior diagnostics
    posterior_rows: List[Dict[str, Any]] = []
    oracle_analytic_checks: Dict[str, Any] = {}
    for mode in modes:
        for seed in seeds:
            bundle = get_or_build_v2_bundle(cfg, mechanism=mechanism, dependency_mode=mode, seed=seed)
            for sp_name, sp in [("train", bundle.train), ("validation", bundle.validation), ("test", bundle.test)]:
                pd_d = sp.posterior_diagnostics
                posterior_rows.append(
                    {
                        "mechanism": mechanism,
                        "dependency_mode": mode,
                        "seed": seed,
                        "split": sp_name,
                        "n_samples": pd_d["n_samples"],
                        "accuracy": pd_d["accuracy"],
                        "nll": pd_d["nll"],
                        "brier_score": pd_d["brier_score"],
                        "entropy": pd_d["entropy"],
                        "normalized_entropy": pd_d["normalized_entropy"],
                        "confusion_matrix": json.dumps(pd_d["confusion_matrix"]),
                    }
                )
            if mode == "condition_only":
                oracle_analytic_checks[f"seed_{seed}"] = bundle.metadata.get(
                    "condition_only_analytic_check", {}
                )
            logger.info(
                "Oracle [%s | %s | seed=%d] key=%s test_post_acc=%.4f nll=%.4f",
                mechanism,
                mode,
                seed,
                bundle.cache_key,
                bundle.test.posterior_diagnostics["accuracy"],
                bundle.test.posterior_diagnostics["nll"],
            )

    # 2. Run 3 modes x 6 ablations x N seeds for FDAR-DGCE
    runs_by_key: Dict[tuple[str, str, str], List[Dict[str, Any]]] = {}
    per_seed_rows: List[Dict[str, Any]] = []

    for mode in modes:
        for ablation in ablations:
            key = (mode, "fdar_dgce", ablation)
            runs_by_key[key] = []
            for seed in seeds:
                res = run_single_v2_experiment(
                    cfg=cfg,
                    mechanism=mechanism,
                    dependency_mode=mode,
                    method="fdar_dgce",
                    ablation=ablation,
                    seed=seed,
                    out_root=out_root,
                    resume=resume,
                )
                runs_by_key[key].append(res)
                per_seed_rows.append(_flatten_per_seed_row(res))
                t = res["test"]
                logger.info(
                    "[%s | fdar_dgce | %-17s | s=%d] GlobalSp=%6.4f | WithinSp=%6s | P@3=%6s | LW1@3=%.4f (Ora=%.4f)",
                    mode,
                    ablation,
                    seed,
                    t["global_spearman"] if np.isfinite(t["global_spearman"]) else float("nan"),
                    f"{t['within_c_spearman']:.4f}" if np.isfinite(t["within_c_spearman"]) else "NA(deg)",
                    f"{t['within_c_precision@3']:.4f}" if np.isfinite(t["within_c_precision@3"]) else "NA(deg)",
                    t["within_c_local_w1@3"],
                    t["oracle_within_c_local_w1@3"],
                )

    # 3. Run V1 Baselines (Raw Euclidean, MSE Encoder, SSL Encoder)
    for mode in modes:
        for method in baseline_methods:
            for ablation in baseline_ablations:
                key = (mode, method, ablation)
                runs_by_key[key] = []
                for seed in seeds:
                    res = run_single_v2_experiment(
                        cfg=cfg,
                        mechanism=mechanism,
                        dependency_mode=mode,
                        method=method,
                        ablation=ablation,
                        seed=seed,
                        out_root=out_root,
                        resume=resume,
                    )
                    runs_by_key[key].append(res)
                    per_seed_rows.append(_flatten_per_seed_row(res))
                agg_tmp = aggregate_seed_runs(runs_by_key[key], bootstrap_reps=100)
                m_sp = agg_tmp["metrics"]["global_spearman"]["mean"]
                wc_sp = agg_tmp["metrics"]["within_c_spearman"]["mean"]
                logger.info(
                    "Baseline [%s | %-13s | %-14s] Mean GlobalSp=%6.4f | WithinSp=%6s",
                    mode,
                    method,
                    ablation,
                    m_sp,
                    f"{wc_sp:.4f}" if np.isfinite(wc_sp) else "NA(deg)",
                )

    # 4. Aggregate metrics with group-level Cluster Bootstrap CIs
    agg_rows: List[Dict[str, Any]] = []
    aggregated_nested: Dict[str, Any] = {}
    for (mode, method, ablation), run_list in runs_by_key.items():
        agg = aggregate_seed_runs(run_list, bootstrap_reps=boot_reps, confidence_level=conf_lvl)
        aggregated_nested.setdefault(mode, {}).setdefault(method, {})[ablation] = agg
        row = {
            "mechanism": mechanism,
            "dependency_mode": mode,
            "method": method,
            "ablation": ablation,
            "n_seeds": agg["n_seeds"],
            "any_within_c_degenerate": agg["any_within_c_degenerate"],
        }
        for mk, mv in agg["metrics"].items():
            row[f"{mk}_mean"] = mv["mean"]
            row[f"{mk}_std"] = mv["std"]
            row[f"{mk}_ci_low"] = mv["cluster_ci_low"]
            row[f"{mk}_ci_high"] = mv["cluster_ci_high"]
        agg_rows.append(row)

    # 5. Paired Group-Level Cluster Bootstrap Comparisons
    paired_rows: List[Dict[str, Any]] = []
    compare_metrics = ["within_c_spearman", "within_c_precision@3", "within_c_local_w1@3"]
    for mode in modes:
        full_runs = runs_by_key[(mode, "fdar_dgce", "full")]
        # Compare Full vs each ablation
        for ab_other in [a for a in ablations if a != "full"]:
            other_runs = runs_by_key[(mode, "fdar_dgce", ab_other)]
            for mk in compare_metrics:
                pc = compute_paired_ablation_comparison(
                    full_runs, other_runs, metric_key=mk, bootstrap_reps=boot_reps, confidence_level=conf_lvl
                )
                paired_rows.append(
                    {
                        "mechanism": mechanism,
                        "dependency_mode": mode,
                        "comparison": f"fdar_full_vs_{ab_other}",
                        "metric": mk,
                        **pc,
                    }
                )
        # Compare FDAR Full vs Baselines Full
        for bm in baseline_methods:
            if (mode, bm, "full") in runs_by_key:
                b_runs = runs_by_key[(mode, bm, "full")]
                for mk in compare_metrics:
                    pc = compute_paired_ablation_comparison(
                        full_runs, b_runs, metric_key=mk, bootstrap_reps=boot_reps, confidence_level=conf_lvl
                    )
                    paired_rows.append(
                        {
                            "mechanism": mechanism,
                            "dependency_mode": mode,
                            "comparison": f"fdar_full_vs_{bm}_full",
                            "metric": mk,
                            **pc,
                        }
                    )

    # 6. Mechanism-level Oracle validation summary (all 4 mechanisms)
    mech_validation = {
        m: validate_mechanism_statistics(m, n_per_state=120, seed=42)
        for m in ("temporal", "coupling", "heavy_tail", "multimodal")
    }
    cond_only_analytic = validate_condition_only_analytic_w1(seed=42)

    elapsed = round(time.time() - t0, 2)
    summary = {
        "stage": cfg["project"]["stage"],
        "mechanism": mechanism,
        "modes": modes,
        "ablations": ablations,
        "baseline_methods": baseline_methods,
        "seeds": seeds,
        "elapsed_sec": elapsed,
        "oracle_analytic_checks": oracle_analytic_checks,
        "condition_only_analytic_validation": cond_only_analytic,
        "mechanism_validation": mech_validation,
        "aggregated": aggregated_nested,
    }

    with open(out_root / "phase2a_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if not args.smoke:
        pd.DataFrame(per_seed_rows).to_csv(report_metrics_dir / "per_seed.csv", index=False)
        pd.DataFrame(agg_rows).to_csv(report_metrics_dir / "aggregated_metrics.csv", index=False)
        pd.DataFrame(paired_rows).to_csv(report_metrics_dir / "paired_comparisons.csv", index=False)
        pd.DataFrame(posterior_rows).to_csv(report_metrics_dir / "posterior_metrics.csv", index=False)
        with open(report_metrics_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    logger.info("Phase 2A (%s) finished cleanly in %.2fs", tag, elapsed)


if __name__ == "__main__":
    main()
