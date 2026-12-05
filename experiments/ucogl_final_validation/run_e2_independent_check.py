"""Matched-reference distance errors and held-out ordinal reliability diagnostics."""

from datetime import datetime, timezone
import json
import platform
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.special import ndtr
import torch
import yaml

from experiments.ucogl_final_validation.run_e2_distance import _eval_vs_oracle
from fdgnet.training.trainer import resolve_device
from fdgnet.ucogl.distances import TrajectoryMapConfig, compute_pairwise_distances
from fdgnet.ucogl.oracle import _sample_mc_clouds_raw, build_ucogl_oracle
from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.metrics.finite_sample_distance import estimate_median_bandwidth
from fdgnet.v2_2.metrics.distance_uncertainty import safe_spearman


def main() -> None:
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    configs = PROJECT_ROOT / "configs/ucogl_final_validation"
    reports = PROJECT_ROOT / "reports/ucogl_final_validation"
    base = yaml.safe_load((configs / "e2_distance.yaml").read_text())
    cfg = yaml.safe_load((configs / "e2_independent_check.yaml").read_text())
    out = reports / "e2_independent_check"
    out.mkdir(parents=True, exist_ok=True)
    mode = base["task_mode"]
    device = resolve_device(base["project"]["device"])
    trajectory = TrajectoryMapConfig(alphas=tuple(base["traj_alphas"]))
    e1 = reports / "e1_oracle"
    index = pd.read_csv(e1 / "e1_oracle_summary.csv").set_index(["task_mode", "mechanism"])
    n = base["n_anchors"]
    ii, jj = np.triu_indices(n, k=1)
    a, b, c = np.indices((n, n, n))
    distinct = (a != b) & (a != c) & (b < c)
    a, b, c = a[distinct], b[distinct], c[distinct]
    pair_lookup = np.zeros((n, n), dtype=int)
    pair_lookup[ii, jj] = pair_lookup[jj, ii] = np.arange(len(ii))
    raw_metrics = []
    metric_summary = []
    ordinal_rows = []
    radius = np.sqrt(np.log(2 / cfg["hoeffding_delta"]) / (2 * max(cfg["block_sizes"])))
    with np.load(e1 / "e1_oracle_distance_matrices.npz") as e1_matrices:
        for cell, mechanism in enumerate(base["mechanisms"]):
            oracle = build_ucogl_oracle(mechanism, mode, base["history_length"], base["prediction_length"])
            prefix = f"{mode}__{mechanism}__"
            histories, conditions, posteriors, scales = (
                e1_matrices[prefix + name] for name in ("history_raw", "condition_raw", "posterior", "scales")
            )
            reference_energy = e1_matrices[prefix + "trajectory_energy"][ii, jj]
            seed_base = 2_000_000_000_000 + cfg["seed"] * 10_000_000 + cell * 1_000_000

            def sample(m, stream):
                return _sample_mc_clouds_raw(oracle, histories, conditions, posteriors, m, seed_base + stream * 1000)

            pilot = sample(128, 0) / scales[None, None, None, :]
            bandwidth = estimate_median_bandwidth(pilot.reshape(n, 128, -1), seed=cfg["seed"])

            def distances(clouds, metric):
                return compute_pairwise_distances(clouds, scales, ii, jj, metric=metric, traj_cfg=trajectory,
                                                  device=device, seed=cfg["seed"], mmd_bandwidth=bandwidth)

            clouds = {m: [sample(m, 20 + 10 * i + t) for t in range(cfg["metric_trials"])]
                      for i, m in enumerate(cfg["metric_budgets"])}
            for metric in base["metrics"]:
                if metric == "trajectory_energy":
                    reference = reference_energy
                    record = index.loc[(mode, mechanism)]
                    status, m_ref = record.status, int(record.final_m_ref)
                    rho, relative = float(record.final_self_spearman), float(record.final_self_rel_err)
                else:
                    m_ref = cfg["reference_budget"][metric]
                    first, second = [distances(sample(m_ref, s), metric) for s in (1, 2)]
                    reference = (first + second) * 0.5
                    rho = safe_spearman(first, second)
                    relative = np.abs(first - second).mean() / max(np.abs(reference).mean(), 1e-8)
                    status = "CONVERGED" if rho >= 0.95 and relative <= 0.05 else "REFERENCE_UNRESOLVED"
                for m, trials in clouds.items():
                    if metric == "exact_w1_lsa" and m > base["exact_w1_max_m"]:
                        continue
                    values = np.stack([distances(trial, metric) for trial in trials])
                    common = {"mechanism": mechanism, "metric": metric, "M": m, "reference_M": m_ref,
                              "reference_status": status, "reference_rho": rho, "reference_relative_error": relative}
                    metric_summary.append({**common, **_eval_vs_oracle(values, reference)})
                    for trial, estimates in enumerate(values):
                        raw_metrics.extend({**common, "trial": trial, "i": i, "j": j,
                                            "estimate": val, "reference": target}
                                           for i, j, val, target in zip(ii, jj, estimates, reference))

            if index.loc[(mode, mechanism), "status"] != "CONVERGED":
                print(f"[E2 independent] {mechanism}: ordinal audit excluded by reference gate", flush=True)
                continue
            delta = reference_energy[pair_lookup[a, c]] - reference_energy[pair_lookup[a, b]]
            signs = np.sign(delta)
            valid = signs != 0
            left, right = pair_lookup[a[valid], b[valid]], pair_lookup[a[valid], c[valid]]
            signs = signs[valid]
            repeat_count = max(cfg["block_sizes"])
            total = cfg["calibration_repeats"] + cfg["evaluation_blocks"] * repeat_count
            draws = np.stack([distances(sample(cfg["batch_size"], 100 + i), "trajectory_energy") for i in range(total)])
            margins = (draws[:, right] - draws[:, left]) * signs
            calibration = margins[:cfg["calibration_repeats"]]
            evaluation = margins[cfg["calibration_repeats"]:].reshape(cfg["evaluation_blocks"], repeat_count, -1)
            p = (np.sign(calibration[:repeat_count]).mean(axis=0) + 1) / 2
            reliability = np.maximum(p, 1 - p)
            lower = np.maximum(reliability - radius, 0.5)
            held_out_p = (np.sign(evaluation).mean(axis=(0, 1)) + 1) / 2
            direction = np.sign(p - 0.5)
            estimated_snr = calibration.mean(axis=0) / np.sqrt(np.maximum(calibration.var(axis=0, ddof=1), 1e-12))
            for r in cfg["block_sizes"]:
                empirical = (evaluation[:, :r].mean(axis=1) < 0).mean(axis=0)
                normal = ndtr(-np.sqrt(r) * estimated_snr)
                gaussian_proxy = np.exp(-0.5 * r * np.maximum(estimated_snr, 0) ** 2)
                ordinal_rows.extend({"mechanism": mechanism, "i": int(i), "j": int(j), "k": int(k),
                                     "reference_sign": int(sign), "reference_margin": abs(float(margin)),
                                     "calibration_snr": snr, "p_ref_calibration": pr, "q_hat": q,
                                     "q_lower": ql, "empirical_majority_correct": dr > 0,
                                     "empirical_majority_decisive": dr != 0,
                                     "held_out_majority_agreement": (hp if dr > 0 else (1 - hp if dr < 0 else 0.5)),
                                     "held_out_correctness": hp, "R_mean": r, "held_out_error": err,
                                     "normal_tail_plugin": norm, "subgaussian_shape_plugin": proxy}
                                    for i, j, k, sign, margin, snr, pr, q, ql, dr, hp, err, norm, proxy in zip(
                                        a[valid], b[valid], c[valid], signs, delta[valid], estimated_snr,
                                        p, reliability, lower, direction, held_out_p, empirical, normal, gaussian_proxy))
            print(f"[E2 independent] {mechanism} complete ({time.perf_counter()-clock:.1f}s)", flush=True)
    outputs = {"matched_metric_raw.csv": raw_metrics, "matched_metric_summary.csv": metric_summary,
               "held_out_ordinal_raw.csv": ordinal_rows}
    for name, rows in outputs.items():
        pd.DataFrame(rows).to_csv(out / name, index=False)
    manifest = {"status": "completed", "config": cfg, "outputs": list(outputs),
                "start_utc": started.isoformat(), "end_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": time.perf_counter() - clock,
                "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                "environment": {"python": platform.python_version(), "torch": torch.__version__, "device": str(device)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
