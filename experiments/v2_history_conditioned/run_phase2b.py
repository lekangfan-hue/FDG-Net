"""Phase 2B Runner: All four statistical mechanisms (temporal, coupling, heavy_tail, multimodal) under Joint mode."""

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
from fdgnet.v2.training import (
    aggregate_seed_runs,
    compute_paired_ablation_comparison,
    load_v2_config,
    run_single_v2_experiment,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cfg = load_v2_config(PROJECT_ROOT / "configs/v2/phase2b_all_mechanisms.yaml")
    logger = setup_logger("v2_phase2b", PROJECT_ROOT / "outputs/v2_history_conditioned/logs/run_phase2b.log")
    t0 = time.time()

    out_root = PROJECT_ROOT / cfg["project"]["output_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    report_metrics_dir = PROJECT_ROOT / "reports/v2_history_conditioned/metrics"
    report_metrics_dir.mkdir(parents=True, exist_ok=True)

    exp = cfg["experiment"]
    mechanisms: List[str] = list(exp["mechanisms"])
    modes: List[str] = list(exp["modes"])
    ablations: List[str] = list(exp["ablations"])
    baselines: List[str] = list(exp["baseline_methods"])
    seeds: List[int] = [int(s) for s in exp["seeds"]]
    boot_reps = int(cfg.get("bootstrap", {}).get("repetitions", 1000))
    conf_lvl = float(cfg.get("bootstrap", {}).get("confidence_level", 0.95))
    resume = not args.no_resume

    runs_map: Dict[tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    per_seed_rows: List[Dict[str, Any]] = []
    posterior_rows: List[Dict[str, Any]] = []

    for mech in mechanisms:
        for mode in modes:
            for seed in seeds:
                bundle = get_or_build_v2_bundle(cfg, mechanism=mech, dependency_mode=mode, seed=seed)
                pd_te = bundle.test.posterior_diagnostics
                posterior_rows.append(
                    {
                        "mechanism": mech,
                        "dependency_mode": mode,
                        "seed": seed,
                        "split": "test",
                        "accuracy": pd_te["accuracy"],
                        "nll": pd_te["nll"],
                        "brier_score": pd_te["brier_score"],
                        "entropy": pd_te["entropy"],
                        "confusion_matrix": json.dumps(pd_te["confusion_matrix"]),
                    }
                )
                logger.info(
                    "Phase2B Oracle [%s | %s | s=%d] test_post_acc=%.4f nll=%.4f brier=%.4f",
                    mech,
                    mode,
                    seed,
                    pd_te["accuracy"],
                    pd_te["nll"],
                    pd_te["brier_score"],
                )

            # FDAR-DGCE across ablations
            for ab in ablations:
                key = (mech, mode, "fdar_dgce", ab)
                runs_map[key] = []
                for seed in seeds:
                    res = run_single_v2_experiment(
                        cfg, mech, mode, "fdar_dgce", ab, seed, out_root=out_root, resume=resume
                    )
                    runs_map[key].append(res)
                    t = res["test"]
                    per_seed_rows.append(
                        {
                            "mechanism": mech,
                            "dependency_mode": mode,
                            "method": "fdar_dgce",
                            "ablation": ab,
                            "seed": seed,
                            "global_spearman": t["global_spearman"],
                            "within_c_spearman": t["within_c_spearman"],
                            "within_c_precision@3": t["within_c_precision@3"],
                            "within_c_local_w1@3": t["within_c_local_w1@3"],
                            "oracle_within_c_local_w1@3": t["oracle_within_c_local_w1@3"],
                            "desc_location_r2": t.get("desc_location_r2", float("nan")),
                            "desc_temporal_r2": t.get("desc_temporal_r2", float("nan")),
                            "desc_coupling_r2": t.get("desc_coupling_r2", float("nan")),
                            "desc_tail_mode_r2": t.get("desc_tail_mode_r2", float("nan")),
                        }
                    )
                agg_tmp = aggregate_seed_runs(runs_map[key], bootstrap_reps=100)
                logger.info(
                    "Phase2B [%s | %s | fdar_dgce | %-15s] GlobalSp=%.4f WithinSp=%s P@3=%s",
                    mech,
                    mode,
                    ab,
                    agg_tmp["metrics"]["global_spearman"]["mean"],
                    f"{agg_tmp['metrics']['within_c_spearman']['mean']:.4f}"
                    if np.isfinite(agg_tmp["metrics"]["within_c_spearman"]["mean"])
                    else "NA(deg)",
                    f"{agg_tmp['metrics']['within_c_precision@3']['mean']:.4f}"
                    if np.isfinite(agg_tmp["metrics"]["within_c_precision@3"]["mean"])
                    else "NA(deg)",
                )

            # Baselines on full input
            for bm in baselines:
                key = (mech, mode, bm, "full")
                runs_map[key] = []
                for seed in seeds:
                    res = run_single_v2_experiment(
                        cfg, mech, mode, bm, "full", seed, out_root=out_root, resume=resume
                    )
                    runs_map[key].append(res)
                    t = res["test"]
                    per_seed_rows.append(
                        {
                            "mechanism": mech,
                            "dependency_mode": mode,
                            "method": bm,
                            "ablation": "full",
                            "seed": seed,
                            "global_spearman": t["global_spearman"],
                            "within_c_spearman": t["within_c_spearman"],
                            "within_c_precision@3": t["within_c_precision@3"],
                            "within_c_local_w1@3": t["within_c_local_w1@3"],
                            "oracle_within_c_local_w1@3": t["oracle_within_c_local_w1@3"],
                            "desc_location_r2": float("nan"),
                            "desc_temporal_r2": float("nan"),
                            "desc_coupling_r2": float("nan"),
                            "desc_tail_mode_r2": float("nan"),
                        }
                    )
                agg_tmp = aggregate_seed_runs(runs_map[key], bootstrap_reps=100)
                logger.info(
                    "Phase2B [%s | %s | %-13s | full           ] GlobalSp=%.4f WithinSp=%.4f",
                    mech,
                    mode,
                    bm,
                    agg_tmp["metrics"]["global_spearman"]["mean"],
                    agg_tmp["metrics"]["within_c_spearman"]["mean"],
                )

    aggregated: Dict[str, Any] = {}
    paired_rows: List[Dict[str, Any]] = []
    for (mech, mode, method, ab), run_list in runs_map.items():
        agg = aggregate_seed_runs(run_list, bootstrap_reps=boot_reps, confidence_level=conf_lvl)
        aggregated.setdefault(mech, {}).setdefault(mode, {}).setdefault(method, {})[ab] = agg

    for mech in mechanisms:
        for mode in modes:
            full_r = runs_map[(mech, mode, "fdar_dgce", "full")]
            for other_ab in ("drop_history", "shuffle_history", "shuffle_time"):
                if (mech, mode, "fdar_dgce", other_ab) in runs_map:
                    pc = compute_paired_ablation_comparison(
                        full_r,
                        runs_map[(mech, mode, "fdar_dgce", other_ab)],
                        metric_key="within_c_spearman",
                        bootstrap_reps=boot_reps,
                        confidence_level=conf_lvl,
                    )
                    paired_rows.append(
                        {"mechanism": mech, "mode": mode, "comparison": f"full_vs_{other_ab}", **pc}
                    )
            for bm in baselines:
                pc = compute_paired_ablation_comparison(
                    full_r,
                    runs_map[(mech, mode, bm, "full")],
                    metric_key="within_c_spearman",
                    bootstrap_reps=boot_reps,
                    confidence_level=conf_lvl,
                )
                paired_rows.append(
                    {"mechanism": mech, "mode": mode, "comparison": f"fdar_vs_{bm}", **pc}
                )

    summary = {
        "stage": cfg["project"]["stage"],
        "mechanisms": mechanisms,
        "modes": modes,
        "ablations": ablations,
        "baselines": baselines,
        "seeds": seeds,
        "elapsed_sec": round(time.time() - t0, 2),
        "aggregated": aggregated,
        "paired_comparisons": paired_rows,
        "posterior_rows": posterior_rows,
    }
    with open(out_root / "phase2b_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(per_seed_rows).to_csv(report_metrics_dir / "phase2b_per_seed.csv", index=False)
    with open(report_metrics_dir / "phase2b_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Phase 2B finished cleanly in %.2fs", summary["elapsed_sec"])


if __name__ == "__main__":
    main()
