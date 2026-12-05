"""E4 Runner: Finite-Sample Generalization (G, A, H with STRICTLY FROZEN tokenization, M, R fixed-B & expand-B)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.ucogl.statistics import hierarchical_cluster_bootstrap_ci
from fdgnet.ucogl.trainer import build_ucogl_dataset_bundle, train_and_eval_ucogl


def main() -> None:
    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/ucogl_final_validation/e4_generalization.yaml").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "reports/ucogl_final_validation/e4_generalization"
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = PROJECT_ROOT / "outputs/ucogl_final_validation/runs/e4"
    run_root.mkdir(parents=True, exist_ok=True)

    hp_path = PROJECT_ROOT / "reports/ucogl_final_validation/e3_comparison/e3_selected_hyperparams_val_only.json"
    sel = json.loads(hp_path.read_text(encoding="utf-8")) if hp_path.exists() else {"tau_temp": 0.15, "gamma": 1.0, "delta": 0.10}
    tau_temp, gamma, delta = float(sel["tau_temp"]), float(sel["gamma"]), float(sel["delta"])

    metric = str(cfg["primary_metric"])
    alphas = tuple(float(a) for a in cfg["traj_alphas"])
    tmode = str(cfg["task_mode"])
    dseeds = [int(s) for s in cfg["data_seeds"]]
    tseeds = [int(s) for s in cfg["train_seeds"]]
    base = cfg["base"]
    sw = cfg["sweeps"]
    methods = ("M2_within_hard", "A2_soft_bce", "UCOGL")

    # Build deduplicated sweep jobs (each single-factor sweep changes ONLY ONE variable!)
    jobs = []
    for g in sw["G_values"]:
        jobs.append(("sweep_G", int(g), int(base["A"]), int(base["H"]), int(base["R"]), int(base["M"])))
    for a in sw["A_values"]:
        jobs.append(("sweep_A", int(base["G"]), int(a), int(base["H"]), int(base["R"]), int(base["M"])))
    for h in sw["H_values"]:
        jobs.append(("sweep_H", int(base["G"]), int(base["A"]), int(h), int(base["R"]), int(base["M"])))
    for m in sw["M_values"]:
        jobs.append(("sweep_M", int(base["G"]), int(base["A"]), int(base["H"]), int(base["R"]), int(m)))
    for r in sw["R_expand_values"]:
        jobs.append(("sweep_R_expand", int(base["G"]), int(base["A"]), int(base["H"]), int(r), int(base["M"])))
    for r, m in sw["RM_fixed_B_pairs"]:
        jobs.append(("sweep_RM_fixed_B", int(base["G"]), int(base["A"]), int(base["H"]), int(r), int(m)))

    unique_cfgs = sorted(set((g, a, h, r, m) for _, g, a, h, r, m in jobs))
    raw_rows: List[Dict[str, Any]] = []
    cell_cache: Dict[tuple, List[Dict[str, Any]]] = {}

    print(
        f"[E4 | Finite-Sample Generalization] Fixed patch_size={cfg['model']['patch_size']}, "
        f"data_seeds={dseeds}, train_seeds={tseeds}, {len(unique_cfgs)} unique (G,A,H,R,M) configs...",
        flush=True,
    )

    for mech in cfg["mechanisms"]:
        for g, a, h, r, m in unique_cfgs:
            key = (mech, g, a, h, r, m)
            cell_rows = []
            for ds in dseeds:
                ub = build_ucogl_dataset_bundle(
                    mechanism=mech, task_mode=tmode, metric=metric, traj_alphas=alphas,
                    history_length=h, prediction_length=24,
                    n_train_groups=g, n_val_groups=int(base["n_val_groups"]), n_test_groups=int(base["n_test_groups"]),
                    anchors_per_group=a, n_reps=r, mc_per_rep=m, mc_test_ref=int(base["mc_test_ref"]),
                    data_seed=ds, within_condition_pairs_only=True,
                )
                for meth in methods:
                    for ts in tseeds:
                        rd = run_root / mech / f"G{g}_A{a}_H{h}_R{r}_M{m}" / f"ds_{ds}" / meth / f"ts_{ts}"
                        res = train_and_eval_ucogl(
                            ub, cfg, meth, train_seed=ts, run_dir=rd,
                            tau_temp=tau_temp, gamma=gamma, delta=delta, compute_local_w1=False, resume=True,
                        )
                        cell_rows.append(
                            {
                                "mechanism": mech, "method": meth, "data_seed": ds, "train_seed": ts,
                                "G": g, "A": a, "N": g * a, "H": h, "R": r, "M": m, "total_B": r * m,
                                "patch_size": res["patch_size"],
                                "within_c_spearman": res["test"]["within_c_spearman"],
                                "within_c_kendall": res["test"]["within_c_kendall"],
                                "within_c_pairwise_acc": res["test"]["within_c_pairwise_acc"],
                                "within_c_local_dist@3": res["test"]["within_c_local_dist@3"],
                                "active_fraction": res["telemetry"]["active_fraction_mean"],
                            }
                        )
            cell_cache[key] = cell_rows
        print(f"  [E4 | {mech}] complete ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Emit clean sweep-tagged raw & aggregated tables
    agg_rows: List[Dict[str, Any]] = []
    for mech in cfg["mechanisms"]:
        for sname, g, a, h, r, m in jobs:
            c_rows = cell_cache[(mech, g, a, h, r, m)]
            for cr in c_rows:
                raw_rows.append({"sweep": sname, **cr})
            df_c = pd.DataFrame(c_rows)
            for meth in methods:
                sm = df_c[df_c["method"] == meth]
                ci = hierarchical_cluster_bootstrap_ci(sm, "within_c_spearman", cluster_col="data_seed", seed=42)
                agg_rows.append(
                    {
                        "sweep": sname, "mechanism": mech, "method": meth,
                        "G": g, "A": a, "N": g * a, "H": h, "R": r, "M": m, "total_B": r * m,
                        "patch_size": int(cfg["model"]["patch_size"]),
                        "within_c_spearman_mean": ci["mean"],
                        "within_c_spearman_std_data": ci["std_data_cluster"],
                        "within_c_spearman_ci_low": ci["ci_low"],
                        "within_c_spearman_ci_high": ci["ci_high"],
                        "within_c_pairwise_acc_mean": float(sm["within_c_pairwise_acc"].mean()),
                        "within_c_local_dist@3_mean": float(sm["within_c_local_dist@3"].mean()),
                    }
                )

    pd.DataFrame(raw_rows).to_csv(out_dir / "e4_generalization_raw.csv", index=False)
    pd.DataFrame(agg_rows).to_csv(out_dir / "e4_generalization_summary.csv", index=False)

    manifest = {
        "experiment": "E4_Finite_Sample_Generalization_G_A_H_M_R",
        "start_utc": t_start,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "frozen_patch_size": int(cfg["model"]["patch_size"]),
        "frozen_patch_stride": int(cfg["model"]["patch_stride"]),
        "data_seeds": dseeds,
        "train_seeds": tseeds,
        "outputs": ["e4_generalization_raw.csv", "e4_generalization_summary.csv"],
    }
    (out_dir / "manifest_e4.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[E4] Complete in {time.perf_counter()-t0:.1f}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
