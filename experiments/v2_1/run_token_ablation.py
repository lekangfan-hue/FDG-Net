"""Phase C2 Runner: Distribution Tokens Ablation (A-H + param-matched control, 3-seed screen -> 10-seed confirm)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from fdgnet.utils.config import PROJECT_ROOT, load_yaml, merge_configs
from fdgnet.utils.logger import setup_logger
from fdgnet.v2.data import get_or_build_v2_bundle
from fdgnet.v2_1.metrics import (
    hierarchical_bootstrap_group_metric,
    hierarchical_bootstrap_pooled_spearman,
)
from fdgnet.v2_1.models import TOKEN_ABLATION_SPECS, build_token_ablation_dgce
from fdgnet.v2_1.training import load_group_pair_tables, run_v2_1_model


def main() -> None:
    base = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    conf = load_yaml(PROJECT_ROOT / "configs/v2_1/confirmatory.yaml")
    t_cfg = load_yaml(PROJECT_ROOT / "configs/v2_1/token_ablation.yaml")
    cfg = merge_configs(merge_configs(base, conf), t_cfg)

    logger = setup_logger("v2_1_phase_c2_token", PROJECT_ROOT / "outputs/v2_1/logs/phase_c2_token_ablation.log")
    t0 = time.time()

    out_root = PROJECT_ROOT / cfg["project"]["output_dir"]
    report_dir = PROJECT_ROOT / cfg["project"]["report_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    exp = cfg["experiment"]
    mechanisms: List[str] = list(exp["mechanisms"])
    mode = str(exp["dependency_mode"])
    screen_variants: List[str] = list(exp["screen_variants"])
    confirm_variants: List[str] = list(exp["confirm_variants"])
    screen_seeds: List[int] = [int(s) for s in exp["screen_seeds"]]
    confirm_seeds: List[int] = [int(s) for s in exp["confirm_seeds"]]
    cache_dir = PROJECT_ROOT / cfg["project"]["cache_dir"]

    rows: List[Dict[str, Any]] = []

    for mech in mechanisms:
        bundles = {
            s: get_or_build_v2_bundle(cfg, mechanism=mech, dependency_mode=mode, seed=s, cache_dir=cache_dir)
            for s in confirm_seeds
        }
        desc_dims = {k: int(v.shape[1]) for k, v in bundles[confirm_seeds[0]].train.descriptors_norm.items()}

        for vname in screen_variants:
            spec = TOKEN_ABLATION_SPECS[vname]
            _, prof = build_token_ablation_dgce(vname, 5, 48, 4, desc_dims)
            use_seeds = confirm_seeds if vname in confirm_variants else screen_seeds
            stage_label = "confirm_10seeds" if vname in confirm_variants else "screen_3seeds"

            runs, tabs = [], []
            for s in use_seeds:
                rdir = out_root / mech / vname / f"seed_{s}"
                res = run_v2_1_model(
                    bundles[s],
                    cfg,
                    "fdar_dgce",
                    "full",
                    s,
                    rdir,
                    model_override={"active_tokens": spec["active_tokens"], "hidden_dim": spec["hidden_dim"]},
                    resume=True,
                )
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
            rows.append(
                {
                    "mechanism": mech,
                    "variant": vname,
                    "stage": stage_label,
                    "active_tokens": ",".join(spec["active_tokens"]),
                    "trainable_params": prof["trainable_params"],
                    "approx_flops_m": round(prof["approx_forward_flops"] / 1e6, 3),
                    "embedding_dim": prof["embedding_dim"],
                    "mean_train_sec": round(float(np.mean([r["runtime"]["total_sec"] for r in runs])), 2),
                    "n_seeds": len(use_seeds),
                    "pooled_within_c_point": h_sp["point"],
                    "pooled_within_c_ci_low": h_sp["ci_low"],
                    "pooled_within_c_ci_high": h_sp["ci_high"],
                    "within_c_p3": h_p3["point"],
                    "within_c_lw1_3": h_lw3["point"],
                }
            )
            logger.info(
                "TokenAbl [%s | %-28s | %2ds] Params=%d FLOPs=%.2fM PooledWithinC=%.4f [%.4f, %.4f] P@3=%.4f",
                mech,
                vname,
                len(use_seeds),
                prof["trainable_params"],
                prof["approx_forward_flops"] / 1e6,
                h_sp["point"],
                h_sp["ci_low"],
                h_sp["ci_high"],
                h_p3["point"],
            )

    df = pd.DataFrame(rows)
    df.to_csv(report_dir / "token_ablation.csv", index=False)
    # Combined ablation CSV per Section 14
    loss_csv = report_dir / "loss_ablation.csv"
    if loss_csv.exists():
        loss_df = pd.read_csv(loss_csv)
        loss_df["ablation_type"] = "loss"
        t_df = df.copy()
        t_df["ablation_type"] = "token"
        pd.concat([loss_df, t_df], ignore_index=True).to_csv(report_dir / "ablation_results.csv", index=False)

    with open(out_root / "phase_c2_token_summary.json", "w", encoding="utf-8") as f:
        json.dump({"elapsed_sec": round(time.time() - t0, 2), "token_ablation": rows}, f, indent=2)

    lines = [
        f"| {r['mechanism']} | `{r['variant']}` | {r['n_seeds']} | {r['trainable_params']:,} | "
        f"{r['approx_flops_m']:.2f}M | {r['embedding_dim']} | {r['mean_train_sec']:.2f}s | "
        f"{r['pooled_within_c_point']:.4f} [{r['pooled_within_c_ci_low']:.4f}, {r['pooled_within_c_ci_high']:.4f}] | "
        f"{r['within_c_p3']:.4f} | {r['within_c_lw1_3']:.4f} |"
        for r in rows
    ]
    md = f"""# Phase C2 — Distribution Tokens Necessity Ablation Report (Parameter-Controlled)

Evaluates all 8 canonical token configurations (`A`–`H`) plus a **parameter-matched single-token control** (`F_only_temporal_param_matched`, `hidden_dim=136`) to separate token specialization from parameter count. Core 5 variants (`A, C, D, E, H`) are confirmed across **10 seeds**; remaining variants are screened across **3 seeds**.

| Mechanism | Variant | Seeds | Params | FLOPs | Emb Dim | Train Time | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}
"""
    (report_dir / "token_ablation.md").write_text(md.strip() + "\n", encoding="utf-8")
    logger.info("Phase C2 token ablation finished in %.2fs", time.time() - t0)


if __name__ == "__main__":
    main()
