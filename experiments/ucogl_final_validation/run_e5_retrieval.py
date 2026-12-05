"""E5 Runner: Leak-Free Future Conditional Distribution Retrieval & Probabilistic Forecasting (Matched Task Modes)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.ucogl.distances import TrajectoryMapConfig
from fdgnet.ucogl.oracle import build_ucogl_oracle
from fdgnet.ucogl.retrieval import (
    build_retrieved_distribution,
    compute_oracle_cross_energy,
    evaluate_ucogl_retrieval,
    retrieval_geometry,
    retrieve_topk_from_distance_matrix,
    retrieve_topk_neighbors,
)
from fdgnet.ucogl.statistics import (
    hierarchical_cluster_bootstrap_ci,
    hierarchical_paired_comparison,
    holm_adjust,
)
from fdgnet.ucogl.trainer import build_ucogl_dataset_bundle, train_and_eval_ucogl


def _raw_history_embedding(bundle, task_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Raw observable input vector: X_norm in history_only; [X_norm, C_norm] in condition_aware (fair matching!)."""
    tr_x = bundle.train.history_norm.reshape(len(bundle.train.history_norm), -1)
    te_x = bundle.test.history_norm.reshape(len(bundle.test.history_norm), -1)
    if task_mode == "condition_aware":
        # Weight condition covariates proportionally so raw baseline also sees observable C_i cleanly
        scale_c = float(np.sqrt(tr_x.shape[1] / max(bundle.train.condition_norm.shape[1], 1)))
        tr_x = np.concatenate([tr_x, scale_c * bundle.train.condition_norm], axis=1)
        te_x = np.concatenate([te_x, scale_c * bundle.test.condition_norm], axis=1)
    return tr_x.astype(np.float32), te_x.astype(np.float32)


def _atomic_csv(data: pd.DataFrame, path) -> None:
    temp = path.with_suffix(".tmp")
    data.to_csv(temp, index=False)
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("e5_retrieval", "e5_partitioned"), default="e5_retrieval")
    parser.add_argument("--task-mode", choices=("condition_aware", "history_only"))
    args = parser.parse_args()
    t_start = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    config_path = PROJECT_ROOT / "configs/ucogl_final_validation/e5_retrieval.yaml"
    study_path = PROJECT_ROOT / f"configs/ucogl_final_validation/{args.study}.yaml"
    e3_config_path = PROJECT_ROOT / "configs/ucogl_final_validation/e3_comparison.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    e3_cfg = yaml.safe_load(e3_config_path.read_text(encoding="utf-8"))
    settings = {} if config_path == study_path else yaml.safe_load(study_path.read_text(encoding="utf-8"))
    cfg = {**cfg, **settings, "dataset": {**cfg["dataset"], **settings.get("dataset", {})}}
    train_cfg = {**e3_cfg, "loss": {**e3_cfg["loss"], **settings.get("loss", {})}}
    modes = [args.task_mode] if args.task_mode else cfg["task_modes"]
    out_dir = PROJECT_ROOT / "reports/ucogl_final_validation" / args.study
    if args.task_mode:
        out_dir = out_dir / args.task_mode
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["project"]["device"])

    hp_path = PROJECT_ROOT / "reports/ucogl_final_validation/e3_comparison/e3_selected_hyperparams_val_only.json"
    sel = json.loads(hp_path.read_text(encoding="utf-8"))
    tau_temp, gamma, delta = float(sel["tau_temp"]), float(sel["gamma"]), float(sel["delta"])
    digest = hashlib.sha256()
    source_paths = [config_path, study_path, e3_config_path, hp_path, PROJECT_ROOT / "experiments/ucogl_final_validation/run_e5_retrieval.py"]
    source_paths.extend(sorted((PROJECT_ROOT / "fdgnet/ucogl").glob("*.py")))
    for path in source_paths:
        digest.update(path.read_bytes())
    fingerprint = digest.hexdigest()
    runs = PROJECT_ROOT / "outputs/ucogl_final_validation/runs"
    shard_dir = runs / args.study / fingerprint[:16]
    shard_dir.mkdir(parents=True, exist_ok=True)

    metric = str(cfg["primary_metric"])
    alphas = tuple(float(a) for a in cfg["traj_alphas"])
    traj_cfg = TrajectoryMapConfig(alphas=alphas)
    dseeds = [int(s) for s in cfg["data_seeds"]]
    tseeds = [int(s) for s in cfg["train_seeds"]]
    k_vals = [int(k) for k in cfg["k_values"]]
    wmode = str(cfg["weighting"])
    ds_cfg = cfg["dataset"]

    methods_eval = ("Raw_History", "DGCE_FDAR", "M1_global_hard", "M2_within_hard", "UCOGL")
    raw_rows: List[Dict[str, Any]] = []

    print(f"[E5 | Non-Leakage Retrieval] Modes={modes}, K={k_vals}, {len(dseeds)} Data Seeds x {len(tseeds)} Train Seeds...", flush=True)

    for tmode in modes:
        for mech_idx, mech in enumerate(cfg["mechanisms"]):
            oracle = build_ucogl_oracle(mech, task_mode=tmode, history_length=int(ds_cfg["history_length"]), prediction_length=int(ds_cfg["prediction_length"]))
            for ds in dseeds:
                cell = shard_dir / tmode / mech / f"ds_{ds}"
                cell.mkdir(parents=True, exist_ok=True)
                shard = cell / "scores.csv"
                if shard.is_file():
                    raw_rows.extend(pd.read_csv(shard).to_dict("records"))
                    continue
                cell_rows = []
                predictions = {}
                ub = build_ucogl_dataset_bundle(mechanism=mech, task_mode=tmode, metric=metric, traj_alphas=alphas, data_seed=ds, **ds_cfg)
                stream = 2 * (cfg["task_modes"].index(tmode) * len(cfg["mechanisms"]) + mech_idx)
                oracle_cross = compute_oracle_cross_energy(oracle, ub, traj_cfg=traj_cfg, m_ref=cfg["cross_reference_m"], device=device, stream=stream)
                reference_b = compute_oracle_cross_energy(oracle, ub, traj_cfg=traj_cfg, m_ref=cfg["cross_reference_m"], device=device, stream=stream + 1)
                lib_f = ub.train.future_observed_raw  # Strictly independent training library!
                te_obs = ub.test.future_observed_raw
                te_eval = ub.test.mc_futures_eval
                assert te_eval is not None

                raw_tr, raw_te = _raw_history_embedding(ub, tmode)
                raw_cache = {}

                for ts in tseeds:
                    emb_map: Dict[str, tuple[np.ndarray, np.ndarray]] = {"Raw_History": (raw_tr, raw_te)}
                    for mkey in methods_eval[1:]:
                        if mkey == "DGCE_FDAR" or not cfg.get("reuse_e3_embeddings", True):
                            rdir = cell / mkey / f"ts_{ts}"
                            train_and_eval_ucogl(ub, train_cfg, mkey, train_seed=ts, run_dir=rdir,
                                                 tau_temp=tau_temp, gamma=gamma, delta=delta, compute_local_w1=False)
                        else:
                            rdir = runs / "e3/confirmatory" / tmode / mech / f"ds_{ds}" / mkey / f"ts_{ts}"
                            previous = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
                            if previous["dataset_hash"] != ub.cache_key or previous["train_seed"] != ts or previous["method"] != mkey:
                                raise ValueError(f"E3 embedding provenance mismatch: {rdir}")
                        emb_map[mkey] = (np.load(rdir / "train_embeddings.npy"), np.load(rdir / "test_embeddings.npy"))

                    for k in k_vals:
                        for m_name in methods_eval:
                            if m_name == "Raw_History" and k in raw_cache:
                                ev = raw_cache[k]
                            else:
                                tr_e, te_e = emb_map[m_name]
                                nbr_i, nbr_w = retrieve_topk_neighbors(te_e, tr_e, k=k, weighting=wmode)
                                ret_f, ret_w = build_retrieved_distribution(nbr_i, nbr_w, lib_f)
                                ev = evaluate_ucogl_retrieval(ret_f, ret_w, nbr_i, oracle_cross, te_eval, te_obs, ub.scales, seed=ds)
                                ev.update({f"stream_b_{key}": val for key, val in retrieval_geometry(nbr_i, reference_b).items()})
                                prediction_key = f"{m_name}_{k}_{ts}"
                                predictions[f"{prediction_key}_indices"] = nbr_i
                                predictions[f"{prediction_key}_weights"] = nbr_w
                                if m_name == "Raw_History":
                                    raw_cache[k] = ev
                            cell_rows.append({"task_mode": tmode, "mechanism": mech, "method": m_name, "k": k, "data_seed": ds, "train_seed": ts, **ev})

                # Oracle Distribution Retrieval Reference (once per data_seed & K; explicitly labeled Reference, NOT theoretical bound)
                for k in k_vals:
                    nbr_i, nbr_w = retrieve_topk_from_distance_matrix(oracle_cross, k=k, weighting=wmode)
                    ret_f, ret_w = build_retrieved_distribution(nbr_i, nbr_w, lib_f)
                    ev_o = evaluate_ucogl_retrieval(ret_f, ret_w, nbr_i, oracle_cross, te_eval, te_obs, ub.scales, seed=ds)
                    ev_o.update({f"stream_b_{key}": val for key, val in retrieval_geometry(nbr_i, reference_b).items()})
                    cell_rows.append({"task_mode": tmode, "mechanism": mech, "method": "Oracle_Reference", "k": k, "data_seed": ds, "train_seed": 0, **ev_o})
                np.savez_compressed(cell / "retrieval_inputs.npz", primary_reference=oracle_cross, independent_reference=reference_b, **predictions)
                _atomic_csv(pd.DataFrame(cell_rows), shard)
                raw_rows.extend(cell_rows)
                print(f"  [E5] {tmode} / {mech} / data seed {ds} complete ({time.perf_counter()-t0:.1f}s)", flush=True)

            df_sub = pd.DataFrame([r for r in raw_rows if r["task_mode"] == tmode and r["mechanism"] == mech and r["k"] == 10])
            s_str = ", ".join(
                f"{m}={df_sub[df_sub['method']==m]['retrieval_regret'].mean():.4f}"
                for m in methods_eval
            )
            print(f"  [E5 {tmode:15s} | {mech:18s} K=10] Regret (↓): {s_str} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_raw = pd.DataFrame(raw_rows)
    _atomic_csv(df_raw, out_dir / "e5_retrieval_raw.csv")

    # Hierarchical cluster summaries + UCOGL vs baselines paired tests on K=10 Retrieval Regret & Local Energy
    agg_rows: List[Dict[str, Any]] = []
    tst_rows: List[Dict[str, Any]] = []
    all_meths = methods_eval + ("Oracle_Reference",)
    metric_cols = [
        "top_k_local_energy", "retrieval_regret", "local_w1",
        "energy_score", "variogram_score", "marginal_crps",
        "coordinate_marginal_coverage_80", "coordinate_marginal_coverage_90", "topk_retrieval_accuracy",
        "joint_rectangle_coverage_80", "joint_rectangle_coverage_90", "stream_b_retrieval_regret", "stream_b_top_k_local_energy",
    ]
    for tmode in modes:
        for mech in cfg["mechanisms"]:
            for k in k_vals:
                sub = df_raw[(df_raw["task_mode"] == tmode) & (df_raw["mechanism"] == mech) & (df_raw["k"] == k)]
                for m_name in all_meths:
                    sm = sub[sub["method"] == m_name]
                    ci_r = hierarchical_cluster_bootstrap_ci(sm, "retrieval_regret", cluster_col="data_seed", seed=42)
                    agg_rows.append(
                        {
                            "task_mode": tmode, "mechanism": mech, "k": k, "method": m_name,
                            "regret_ci_low": ci_r["ci_low"], "regret_ci_high": ci_r["ci_high"],
                            **{c: float(sm[c].mean()) for c in metric_cols},
                        }
                    )
                if k == 10:
                    for bname in methods_eval[:-1]:
                        for mc_col in ("retrieval_regret", "top_k_local_energy", "energy_score"):
                            tr = hierarchical_paired_comparison(
                                sub[sub["method"] == "UCOGL"], sub[sub["method"] == bname],
                                value_col=mc_col, cluster_col="data_seed", unit_col="train_seed", seed=42,
                            )
                            tst_rows.append({"task_mode": tmode, "mechanism": mech, "k": 10, "comparison": f"UCOGL_vs_{bname}", "metric": mc_col, **tr})

    df_tst = pd.DataFrame(tst_rows)
    df_tst["p_holm_ttest_cluster"] = np.nan
    for (_, _), idxs in df_tst.groupby(["task_mode", "metric"]).groups.items():
        df_tst.loc[idxs, "p_holm_ttest_cluster"] = holm_adjust(df_tst.loc[idxs, "p_ttest_cluster"].tolist())

    pd.DataFrame(agg_rows).to_csv(out_dir / "e5_retrieval_summary.csv", index=False)
    df_tst.to_csv(out_dir / "e5_retrieval_paired_tests.csv", index=False)

    manifest = {
        "experiment": "E5_Leak_Free_Distribution_Retrieval_and_Forecasting",
        "start_utc": t_start,
        "end_utc": datetime.now(timezone.utc).isoformat(),
        "duration_sec": round(time.perf_counter() - t0, 2),
        "task_modes": modes,
        "k_values": k_vals,
        "data_seeds": dseeds,
        "train_seeds": tseeds,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "source_fingerprint": fingerprint,
        "worktree_contains_uncommitted_sources": True,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__, "device": str(device)},
        "cross_reference_m_per_stream": cfg["cross_reference_m"],
        "local_w1_equal_cloud_m": 64,
        "raw_input_shards": str(shard_dir.relative_to(PROJECT_ROOT)),
        "status": "completed",
        "outputs": ["e5_retrieval_raw.csv", "e5_retrieval_summary.csv", "e5_retrieval_paired_tests.csv"],
    }
    (out_dir / "manifest_e5.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[E5] Complete in {time.perf_counter()-t0:.1f}s! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
