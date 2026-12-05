"""E1 Runner: Oracle Identifiability, Strict Final-Budget Convergence & Primary Metric Freeze."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Dict, List
import zlib

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.metrics.distance_uncertainty import safe_spearman
from fdgnet.v2_2.oracle.posterior_reference import compute_posterior_calibration_metrics
from fdgnet.ucogl.distances import METRIC_PROVENANCE, TrajectoryMapConfig
from fdgnet.ucogl.oracle import (
    build_ucogl_oracle,
    generate_grouped_anchors,
    validate_oracle_reference,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    config_path = PROJECT_ROOT / "configs/ucogl_final_validation/e1_oracle.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    out_dir = args.output_dir or PROJECT_ROOT / "reports/ucogl_final_validation/e1_oracle"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["project"]["device"])

    traj_cfg = TrajectoryMapConfig(alphas=tuple(float(a) for a in cfg["traj_alphas"]))
    m_levels = [int(m) for m in cfg["m_ref_levels"]]
    p_metric = str(cfg["primary_metric"])
    ctrl_metrics = [str(m) for m in cfg["control_metrics"]]
    n_anc = int(cfg["n_anchors"])
    seed = int(cfg["seed"])

    summary_rows: List[Dict[str, Any]] = []
    conv_rows: List[Dict[str, Any]] = []
    cross_rows: List[Dict[str, Any]] = []
    ref_mats: Dict[str, np.ndarray] = {}

    print(f"[E1 | Oracle Validation] Primary candidate='{p_metric}', M_ref={m_levels}, strict final-budget gate...", flush=True)

    for task_mode in cfg["task_modes"]:
        for mech in cfg["mechanisms"]:
            oracle = build_ucogl_oracle(
                mechanism=mech, task_mode=task_mode,
                history_length=int(cfg["history_length"]), prediction_length=int(cfg["prediction_length"]),
            )
            det_off = zlib.crc32(f"{mech}:{task_mode}".encode("utf-8")) % 997
            # Single condition group (18 anchors sharing exact same C) to inspect pure within-condition identifiability
            anc = generate_grouped_anchors(oracle, n_groups=1, anchors_per_group=n_anc, seed=seed + det_off, task_mode=task_mode)
            # Training-independent scale vector estimated from separate auxiliary draw
            aux = generate_grouped_anchors(oracle, n_groups=4, anchors_per_group=12, seed=seed + 5000 + det_off, task_mode=task_mode)
            scales = np.maximum(aux["future_observed_raw"].reshape(-1, oracle.D).std(axis=0), 1e-4).astype(np.float32)

            p_cal = compute_posterior_calibration_metrics(anc["posterior"], anc["true_state"])

            # 1. Validate Primary Metric (Trajectory-aware Energy Distance) across full M_ref schedule
            res_p = validate_oracle_reference(
                oracle, mech, task_mode, anc["history_raw"], anc["condition_raw"], anc["posterior"], scales,
                metric=p_metric, m_ref_levels=m_levels, traj_cfg=traj_cfg,
                convergence_spearman_min=float(cfg["convergence_spearman_min"]),
                convergence_rel_err_max=float(cfg["convergence_rel_err_max"]),
                top_k=int(cfg["top_k"]), seed=seed, device=device,
            )
            conv_rows.extend(res_p.convergence_rows)
            ref_mats[f"{task_mode}__{mech}__{p_metric}"] = res_p.reference_matrix
            ref_mats[f"{task_mode}__{mech}__scales"] = scales
            ref_mats[f"{task_mode}__{mech}__true_state"] = anc["true_state"]
            ref_mats[f"{task_mode}__{mech}__history_raw"] = anc["history_raw"]
            ref_mats[f"{task_mode}__{mech}__condition_raw"] = anc["condition_raw"]
            ref_mats[f"{task_mode}__{mech}__posterior"] = anc["posterior"]

            # Identifiability ratio: mean distance between different latent states vs same latent state
            pi, pj = np.triu_indices(n_anc, k=1)
            st = anc["true_state"]
            same_st = st[pi] == st[pj]
            diff_st = ~same_st
            v_p = res_p.reference_matrix[pi, pj]
            mean_same = float(np.mean(v_p[same_st])) if np.any(same_st) else float("nan")
            mean_diff = float(np.mean(v_p[diff_st])) if np.any(diff_st) else float("nan")
            ident_ratio = float(mean_diff / max(mean_same, 1e-8)) if np.isfinite(mean_same) else float("nan")

            summary_rows.append(
                {
                    "task_mode": task_mode,
                    "mechanism": mech,
                    "metric": p_metric,
                    "status": res_p.status,
                    "final_m_ref": res_p.final_m_ref,
                    "final_self_spearman": res_p.final_self_spearman,
                    "final_self_kendall": res_p.final_self_kendall,
                    "final_self_rel_err": res_p.final_self_rel_err,
                    "final_topk_overlap": res_p.final_topk_overlap,
                    "posterior_accuracy": p_cal["posterior_accuracy"],
                    "posterior_entropy": p_cal["posterior_entropy"],
                    "mean_dist_same_state": mean_same,
                    "mean_dist_diff_state": mean_diff,
                    "state_identifiability_ratio": ident_ratio,
                }
            )

            # 2. Cross-check control metrics on condition_aware mode (strictly distinguishing Exact W1 vs Sinkhorn!)
            if task_mode == "condition_aware":
                for cm in ctrl_metrics:
                    cm_levels = [int(cfg["exact_w1_max_m"])] if cm == "exact_w1_lsa" else [512, 2048]
                    res_c = validate_oracle_reference(
                        oracle, mech, task_mode, anc["history_raw"], anc["condition_raw"], anc["posterior"], scales,
                        metric=cm, m_ref_levels=cm_levels, traj_cfg=traj_cfg,
                        convergence_spearman_min=float(cfg["convergence_spearman_min"]),
                        convergence_rel_err_max=float(cfg["convergence_rel_err_max"]),
                        top_k=int(cfg["top_k"]), seed=seed + 13, device=device,
                    )
                    v_c = res_c.reference_matrix[pi, pj]
                    cross_rows.append(
                        {
                            "mechanism": mech,
                            "control_metric": cm,
                            "provenance": METRIC_PROVENANCE[cm],
                            "final_m_ref": res_c.final_m_ref,
                            "status": res_c.status,
                            "self_spearman": res_c.final_self_spearman,
                            "self_rel_err": res_c.final_self_rel_err,
                            "spearman_vs_trajectory_energy": safe_spearman(v_c, v_p),
                        }
                    )

            print(
                f"  [{task_mode:15s} | {mech:20s}] {p_metric}: {res_p.status:20s} "
                f"(M={res_p.final_m_ref}, self_rho={res_p.final_self_spearman:.4f}, rel_err={res_p.final_self_rel_err:.4f}, ratio={ident_ratio:.2f})",
                flush=True,
            )

    df_sum = pd.DataFrame(summary_rows)
    df_conv = pd.DataFrame(conv_rows)
    df_cross = pd.DataFrame(cross_rows)
    df_sum.to_csv(out_dir / "e1_oracle_summary.csv", index=False)
    df_conv.to_csv(out_dir / "e1_oracle_convergence.csv", index=False)
    df_cross.to_csv(out_dir / "e1_cross_metric_validation.csv", index=False)
    np.savez_compressed(out_dir / "e1_oracle_distance_matrices.npz", **ref_mats)

    n_conv = int((df_sum["status"] == "CONVERGED").sum())
    n_tot = int(len(df_sum))
    manifest = {
        "experiment": "E1_Oracle_Identifiability_and_Metric_Freeze",
        "status": "completed",
        "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "configuration_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "configuration": cfg,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"},
        "start_utc": t_start,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "primary_metric_frozen": p_metric,
        "traj_alphas": list(traj_cfg.alphas),
        "convergence_gate": {
            "strict_final_budget_only": True,
            "final_m_ref": m_levels[-1],
            "self_spearman_min": float(cfg["convergence_spearman_min"]),
            "self_rel_err_max": float(cfg["convergence_rel_err_max"]),
        },
        "converged_cells": f"{n_conv}/{n_tot}",
        "outputs": [
            "e1_oracle_summary.csv",
            "e1_oracle_convergence.csv",
            "e1_cross_metric_validation.csv",
            "e1_oracle_distance_matrices.npz",
        ],
    }
    (out_dir / "manifest_e1.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[E1] Complete in {time.perf_counter()-t0:.1f}s! Converged: {n_conv}/{n_tot}. Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
