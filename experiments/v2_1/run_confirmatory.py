"""Phase B Runner: 10-Seed Confirmatory Experiments on Temporal & Coupling across 3 modes, core ablations & baselines."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from fdgnet.utils.config import PROJECT_ROOT, load_yaml, merge_configs
from fdgnet.utils.logger import setup_logger
from fdgnet.v2.data import get_or_build_v2_bundle
from fdgnet.v2_1.metrics import (
    benjamini_hochberg_correction,
    format_p_value,
    hierarchical_bootstrap_group_metric,
    hierarchical_bootstrap_pooled_spearman,
    holm_correction,
    paired_group_sign_flip_test,
    paired_hierarchical_bootstrap_pooled_spearman,
)
from fdgnet.v2_1.training import load_group_pair_tables, run_v2_1_model


def _load_cfg() -> Dict[str, Any]:
    base = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    v21 = load_yaml(PROJECT_ROOT / "configs/v2_1/confirmatory.yaml")
    return merge_configs(base, v21)


def _extract_seed_group_metric(runs: List[Dict[str, Any]], key: str) -> List[Dict[int, float]]:
    out = []
    for r in runs:
        pg = r["test"].get("per_group", {}).get(key, {})
        out.append({int(g): float(v) for g, v in pg.items()})
    return out


def main() -> None:
    cfg = _load_cfg()
    logger = setup_logger("v2_1_phase_b", PROJECT_ROOT / "outputs/v2_1/logs/phase_b_confirmatory.log")
    t0 = time.time()

    out_root = PROJECT_ROOT / cfg["project"]["output_dir"]
    report_dir = PROJECT_ROOT / cfg["project"]["report_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    exp = cfg["experiment"]
    seeds: List[int] = [int(s) for s in exp["seeds"]]
    mechanisms: List[str] = list(exp["mechanisms"])
    modes: List[str] = list(exp["modes"])
    ablations_by_mode: Dict[str, List[str]] = exp["ablations_by_mode"]
    baselines: List[str] = list(exp["baselines"])
    boot_reps = int(cfg["bootstrap"]["repetitions"])
    n_perm = int(cfg["bootstrap"]["permutations"])
    conf_lvl = float(cfg["bootstrap"]["confidence_level"])

    logger.info(
        "Phase B Confirmatory: mechanisms=%s modes=%s seeds=%d (MC-A=%d, MC-B=%d, MC-C=%d)",
        mechanisms,
        modes,
        len(seeds),
        cfg["oracle"]["mc_samples_w1"],
        cfg["oracle"]["mc_samples_eval"],
        cfg["oracle"]["mc_samples_descriptor"],
    )

    runs_map: Dict[tuple[str, str, str, str], List[Dict[str, Any]]] = {}
    pair_tables_map: Dict[tuple[str, str, str, str], List[Dict[int, tuple[np.ndarray, np.ndarray]]]] = {}
    seed_rows: List[Dict[str, Any]] = []

    for mech in mechanisms:
        for mode in modes:
            # Build/load all 10 seed bundles in isolated outputs/cache_v2_1
            bundles = {
                s: get_or_build_v2_bundle(
                    cfg, mechanism=mech, dependency_mode=mode, seed=s, cache_dir=PROJECT_ROOT / cfg["project"]["cache_dir"]
                )
                for s in seeds
            }
            logger.info("Bundles ready for [%s | %s] across %d seeds", mech, mode, len(seeds))

            # 1. FDAR-DGCE across mode-specific core ablations
            for ab in ablations_by_mode[mode]:
                key = (mech, mode, "fdar_dgce", ab)
                runs_map[key] = []
                pair_tables_map[key] = []
                for s in seeds:
                    rdir = out_root / mech / mode / "fdar_dgce" / ab / f"seed_{s}"
                    res = run_v2_1_model(bundles[s], cfg, "fdar_dgce", ab, s, rdir, resume=True)
                    runs_map[key].append(res)
                    pair_tables_map[key].append(load_group_pair_tables(rdir / "test_group_pairs.npz"))
                    t = res["test"]
                    seed_rows.append(
                        {
                            "mechanism": mech,
                            "dependency_mode": mode,
                            "method": "fdar_dgce",
                            "ablation": ab,
                            "seed": s,
                            "global_spearman": t["global_spearman"],
                            "pooled_within_c_spearman": t["pooled_within_c_spearman"],
                            "group_wise_within_c_spearman": t["group_wise_within_c_spearman_mean"],
                            "within_c_precision@1": t["within_c_precision@1"],
                            "within_c_precision@3": t["within_c_precision@3"],
                            "within_c_precision@5": t["within_c_precision@5"],
                            "within_c_local_w1@3": t["within_c_local_w1@3"],
                            "oracle_within_c_local_w1@3": t["oracle_within_c_local_w1@3"],
                            "desc_location_r2": t.get("desc_location_r2", float("nan")),
                            "desc_temporal_r2": t.get("desc_temporal_r2", float("nan")),
                            "desc_coupling_r2": t.get("desc_coupling_r2", float("nan")),
                            "desc_tail_mode_r2": t.get("desc_tail_mode_r2", float("nan")),
                            "train_sec": res["runtime"]["total_sec"],
                        }
                    )
                ci = hierarchical_bootstrap_pooled_spearman(pair_tables_map[key], repetitions=400, seed=42)
                logger.info(
                    "PhaseB [%s | %-14s | fdar_dgce | %-17s] PooledWithinC=%s [%.3f, %.3f] GlobalMean=%.4f",
                    mech,
                    mode,
                    ab,
                    f"{ci['point']:.4f}" if np.isfinite(ci["point"]) else "NA(deg)",
                    ci["ci_low"] if np.isfinite(ci["ci_low"]) else float("nan"),
                    ci["ci_high"] if np.isfinite(ci["ci_high"]) else float("nan"),
                    float(np.nanmean([r["test"]["global_spearman"] for r in runs_map[key]])),
                )

            # 2. Baselines (Raw, MSE, SSL) on Full input across all 10 seeds
            for bm in baselines:
                key = (mech, mode, bm, "full")
                runs_map[key] = []
                pair_tables_map[key] = []
                for s in seeds:
                    rdir = out_root / mech / mode / bm / "full" / f"seed_{s}"
                    res = run_v2_1_model(bundles[s], cfg, bm, "full", s, rdir, resume=True)
                    runs_map[key].append(res)
                    pair_tables_map[key].append(load_group_pair_tables(rdir / "test_group_pairs.npz"))
                    t = res["test"]
                    seed_rows.append(
                        {
                            "mechanism": mech,
                            "dependency_mode": mode,
                            "method": bm,
                            "ablation": "full",
                            "seed": s,
                            "global_spearman": t["global_spearman"],
                            "pooled_within_c_spearman": t["pooled_within_c_spearman"],
                            "group_wise_within_c_spearman": t["group_wise_within_c_spearman_mean"],
                            "within_c_precision@1": t["within_c_precision@1"],
                            "within_c_precision@3": t["within_c_precision@3"],
                            "within_c_precision@5": t["within_c_precision@5"],
                            "within_c_local_w1@3": t["within_c_local_w1@3"],
                            "oracle_within_c_local_w1@3": t["oracle_within_c_local_w1@3"],
                            "desc_location_r2": float("nan"),
                            "desc_temporal_r2": float("nan"),
                            "desc_coupling_r2": float("nan"),
                            "desc_tail_mode_r2": float("nan"),
                            "train_sec": res["runtime"]["total_sec"],
                        }
                    )
                ci = hierarchical_bootstrap_pooled_spearman(pair_tables_map[key], repetitions=400, seed=42)
                logger.info(
                    "PhaseB [%s | %-14s | %-13s | full             ] PooledWithinC=%s GlobalMean=%.4f",
                    mech,
                    mode,
                    bm,
                    f"{ci['point']:.4f}" if np.isfinite(ci["point"]) else "NA(deg)",
                    float(np.nanmean([r["test"]["global_spearman"] for r in runs_map[key]])),
                )

    # 3. Unified Hierarchical 2000-rep Bootstrap summary table
    conf_rows: List[Dict[str, Any]] = []
    agg_nested: Dict[str, Any] = {}
    for (mech, mode, method, ab), rlist in runs_map.items():
        ptables = pair_tables_map[(mech, mode, method, ab)]
        h_pool = hierarchical_bootstrap_pooled_spearman(ptables, repetitions=boot_reps, confidence_level=conf_lvl, seed=42)
        h_gw = hierarchical_bootstrap_group_metric(
            _extract_seed_group_metric(rlist, "group_wise_within_c_spearman"), repetitions=boot_reps, confidence_level=conf_lvl, seed=43
        )
        h_p3 = hierarchical_bootstrap_group_metric(
            _extract_seed_group_metric(rlist, "within_c_precision@3"), repetitions=boot_reps, confidence_level=conf_lvl, seed=44
        )
        h_lw3 = hierarchical_bootstrap_group_metric(
            _extract_seed_group_metric(rlist, "within_c_local_w1@3"), repetitions=boot_reps, confidence_level=conf_lvl, seed=45
        )
        h_ora3 = hierarchical_bootstrap_group_metric(
            _extract_seed_group_metric(rlist, "oracle_within_c_local_w1@3"), repetitions=boot_reps, confidence_level=conf_lvl, seed=46
        )

        g_vals = [r["test"]["global_spearman"] for r in rlist if np.isfinite(r["test"]["global_spearman"])]
        seed_pool_vals = [
            r["test"]["pooled_within_c_spearman"]
            for r in rlist
            if np.isfinite(r["test"]["pooled_within_c_spearman"])
        ]

        entry = {
            "mechanism": mech,
            "dependency_mode": mode,
            "method": method,
            "ablation": ab,
            "n_seeds": len(rlist),
            "global_spearman_mean": float(np.mean(g_vals)) if g_vals else float("nan"),
            "global_spearman_std": float(np.std(g_vals, ddof=1)) if len(g_vals) > 1 else float("nan"),
            "pooled_within_c_point": h_pool["point"],
            "pooled_within_c_ci_low": h_pool["ci_low"],
            "pooled_within_c_ci_high": h_pool["ci_high"],
            "pooled_within_c_seed_std": float(np.std(seed_pool_vals, ddof=1)) if len(seed_pool_vals) > 1 else float("nan"),
            "group_wise_within_c_mean": h_gw["point"],
            "group_wise_within_c_ci_low": h_gw["ci_low"],
            "group_wise_within_c_ci_high": h_gw["ci_high"],
            "within_c_p3_mean": h_p3["point"],
            "within_c_p3_ci_low": h_p3["ci_low"],
            "within_c_p3_ci_high": h_p3["ci_high"],
            "within_c_lw1_3_mean": h_lw3["point"],
            "within_c_lw1_3_ci_low": h_lw3["ci_low"],
            "within_c_lw1_3_ci_high": h_lw3["ci_high"],
            "oracle_within_c_lw1_3_mean": h_ora3["point"],
        }
        conf_rows.append(entry)
        agg_nested.setdefault(mech, {}).setdefault(mode, {}).setdefault(method, {})[ab] = entry

    # 4. Paired Comparisons with Primary/Secondary Hierarchy + Holm & BH corrections
    paired_rows: List[Dict[str, Any]] = []
    for mech in mechanisms:
        for mode in ("history_only", "joint"):
            f_key = (mech, mode, "fdar_dgce", "full")
            f_runs = runs_map[f_key]
            f_tabs = pair_tables_map[f_key]

            comparisons = [
                ("Primary", "fdar_vs_mse", (mech, mode, "mse_encoder", "full")),
                ("Primary", "fdar_vs_ssl", (mech, mode, "ssl_encoder", "full")),
                ("Primary", "fdar_vs_raw", (mech, mode, "raw_euclidean", "full")),
                ("Primary", "full_vs_shuffle_history", (mech, mode, "fdar_dgce", "shuffle_history")),
                ("Primary", "full_vs_shuffle_time", (mech, mode, "fdar_dgce", "shuffle_time")),
                ("Secondary", "full_vs_drop_condition", (mech, mode, "fdar_dgce", "drop_condition")),
            ]
            for family, cname, b_key in comparisons:
                if b_key not in runs_map:
                    continue
                # Paired Hierarchical Bootstrap for Pooled Within-C Spearman
                p_sp = paired_hierarchical_bootstrap_pooled_spearman(
                    f_tabs, pair_tables_map[b_key], repetitions=boot_reps, confidence_level=conf_lvl, seed=42
                )
                paired_rows.append(
                    {
                        "family": family,
                        "mechanism": mech,
                        "dependency_mode": mode,
                        "comparison": cname,
                        "metric": "pooled_within_c_spearman",
                        "test_type": "paired_hierarchical_bootstrap",
                        "diff_mean": p_sp["diff_point"],
                        "ci_low": p_sp["ci_low"],
                        "ci_high": p_sp["ci_high"],
                        "cohens_dz": p_sp["cohens_dz"],
                        "raw_p_value": p_sp["p_value"],
                    }
                )
                # Group-level sign-flip permutation test for Within-C Precision@3 & Local W1@3
                for g_metric in ("within_c_precision@3", "within_c_local_w1@3"):
                    sf = paired_group_sign_flip_test(
                        _extract_seed_group_metric(f_runs, g_metric),
                        _extract_seed_group_metric(runs_map[b_key], g_metric),
                        n_permutations=n_perm,
                        bootstrap_reps=boot_reps,
                        confidence_level=conf_lvl,
                        seed=42,
                    )
                    paired_rows.append(
                        {
                            "family": family,
                            "mechanism": mech,
                            "dependency_mode": mode,
                            "comparison": cname,
                            "metric": g_metric,
                            "test_type": "paired_group_sign_flip",
                            "diff_mean": sf["diff_mean"],
                            "ci_low": sf["ci_low"],
                            "ci_high": sf["ci_high"],
                            "cohens_dz": sf["cohens_dz"],
                            "raw_p_value": sf["p_value"],
                        }
                    )

    paired_df = pd.DataFrame(paired_rows)
    # Apply Holm within Primary/Secondary families and BH across all tests
    paired_df["holm_p_value"] = np.nan
    for fam in paired_df["family"].unique():
        mask = paired_df["family"] == fam
        paired_df.loc[mask, "holm_p_value"] = holm_correction(paired_df.loc[mask, "raw_p_value"].tolist())
    paired_df["bh_q_value"] = benjamini_hochberg_correction(paired_df["raw_p_value"].tolist())
    paired_df["p_formatted"] = [format_p_value(v) for v in paired_df["raw_p_value"]]
    paired_df["holm_formatted"] = [format_p_value(v) for v in paired_df["holm_p_value"]]

    pd.DataFrame(seed_rows).to_csv(report_dir / "seed_stability.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(report_dir / "confirmatory_metrics.csv", index=False)
    paired_df.to_csv(report_dir / "paired_comparisons.csv", index=False)

    payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "seeds": seeds,
        "mechanisms": mechanisms,
        "modes": modes,
        "aggregated": agg_nested,
    }
    with open(out_root / "phase_b_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Write Phase B Markdown report
    table_lines = []
    for row in conf_rows:
        p_s = (
            f"{row['pooled_within_c_point']:.4f} [{row['pooled_within_c_ci_low']:.4f}, {row['pooled_within_c_ci_high']:.4f}]"
            if np.isfinite(row["pooled_within_c_point"])
            else "NA (deg)"
        )
        p3_s = f"{row['within_c_p3_mean']:.4f}" if np.isfinite(row["within_c_p3_mean"]) else "NA (deg)"
        table_lines.append(
            f"| {row['mechanism']} | {row['dependency_mode']} | `{row['method']}` | `{row['ablation']}` | "
            f"{row['global_spearman_mean']:.4f} | {p_s} | {p3_s} | {row['within_c_lw1_3_mean']:.4f} (Ora {row['oracle_within_c_lw1_3_mean']:.4f}) |"
        )

    prim_lines = []
    for _, r in paired_df[paired_df["metric"] == "pooled_within_c_spearman"].iterrows():
        prim_lines.append(
            f"| {r['family']} | {r['mechanism']} | {r['dependency_mode']} | `{r['comparison']}` | "
            f"{r['diff_mean']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['cohens_dz']:+.2f} | "
            f"{r['p_formatted']} | {r['holm_formatted']} |"
        )

    md = f"""# Phase B — 10-Seed Confirmatory Experiment Report (Temporal & Coupling)

- **Seeds**: `{seeds}` (`10` independent seeds, `80` independent test Condition Groups per configuration)
- **Oracle MC Configuration**: Upgraded per Gate A (`MC-A=64, MC-B=64, MC-C=64`, exact LSA; isolated from V2 `MC-A=32` Pilot)
- **Statistical Inference**: Exact Pooled Within-Condition Spearman with 2-level Hierarchical Bootstrap (`Seed -> Condition Group`, `2,000` reps), group-level paired sign-flip tests (`10,000` permutations), and Holm-Bonferroni correction.

## 1. Confirmatory Summary Table (10 Seeds)

| Mechanism | Mode | Method | Ablation | Global ρ | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ [MC-B] |
|---|---|---|---|---:|---:|---:|---:|
{chr(10).join(table_lines)}

## 2. Paired Confirmatory Hypothesis Tests (Pooled Within-Condition Spearman, Holm-Adjusted)

| Family | Mechanism | Mode | Comparison | Diff [95% Hier. CI] | Cohen's $d_z$ | Raw p | Holm-Adjusted p |
|---|---|---|---|---|---:|---|---|
{chr(10).join(prim_lines)}
"""
    (report_dir / "confirmatory_results.md").write_text(md.strip() + "\n", encoding="utf-8")
    logger.info("Phase B finished cleanly in %.2fs", payload["elapsed_sec"])


if __name__ == "__main__":
    main()
