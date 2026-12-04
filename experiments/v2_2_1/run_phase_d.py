"""Phase D runner: Consistent-backend sample efficiency (N, M, H, R) + Fixed History Identifiability (Oracle Mixture W1)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.oracle.posterior_reference import compute_posterior_calibration_metrics
from fdgnet.v2_2_1.evaluation.geometry_metrics import compute_v221_geometry_metrics
from fdgnet.v2_2_1.oracle.mixture_w1_reference import (
    posterior_euclidean_matrix,
    posterior_hellinger_matrix,
)
from fdgnet.v2_2_1.theory.ranking_error import empirical_ranking_tail_check
from fdgnet.v2_2_1.training.v221_trainer import build_v221_dataset_bundle, train_and_eval_v221


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2_1/sample_efficiency.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2_1/phase_d"
    rep_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = PROJECT_ROOT / "checkpoints/v2_2_1/phase_d"
    ckpt_root.mkdir(parents=True, exist_ok=True)

    # Read Phase C best selected tau & lambda_cross if available
    hp_path = PROJECT_ROOT / "reports/v2_2_1/phase_c/selected_hyperparams.json"
    sel_hp = json.loads(hp_path.read_text(encoding="utf-8")) if hp_path.exists() else {}

    t0 = time.perf_counter()
    base = cfg["base"]
    seeds = [int(s) for s in cfg["seeds"]]
    apg = int(cfg["anchors_per_group"])
    backend = str(cfg["distance_backend"])
    reg = float(cfg["sinkhorn_reg"])

    se_rows: List[Dict[str, Any]] = []
    hist_rows: List[Dict[str, Any]] = []
    tail_rows: List[Dict[str, Any]] = []

    print(f"[Phase D] Sample Efficiency (N, M, H, R) with STRICTLY consistent backend='{backend}'...", flush=True)

    for mech in cfg["mechanisms"]:
        tau = float(sel_hp.get(mech, {}).get("selective_tau", 0.80))

        # Build deduplicated (N, M, H, R) configs across single-factor & 2-factor sweeps
        # Keep R_build = max(R) when sweeping R so R in {1..40} reuses the exact same bundle!
        sweep_jobs = []
        for n_v in cfg["sweeps"]["N_values"]:
            sweep_jobs.append(("sweep_N", int(n_v), int(base["M"]), int(base["H"]), int(base["R"])))
        for m_v in cfg["sweeps"]["M_values"]:
            sweep_jobs.append(("sweep_M", int(base["N"]), int(m_v), int(base["H"]), int(base["R"])))
        for h_v in cfg["sweeps"]["H_values"]:
            sweep_jobs.append(("sweep_H", int(base["N"]), int(base["M"]), int(h_v), int(base["R"])))
        for r_v in cfg["sweeps"]["R_values"]:
            sweep_jobs.append(("sweep_R", int(base["N"]), int(base["M"]), int(base["H"]), int(r_v)))
        for n_v, m_v in cfg["two_factor_nm"]:
            sweep_jobs.append(("two_factor_NM", int(n_v), int(m_v), int(base["H"]), int(base["R"])))

        # Cache built bundles by (N, M, H)
        bundle_cache: Dict[tuple[int, int, int], Any] = {}
        res_cache: Dict[tuple[int, int, int, int, str], Dict[str, float]] = {}

        unique_nmhr = sorted(set((n, m, h, r) for _, n, m, h, r in sweep_jobs))
        for n_v, m_v, h_v, r_v in unique_nmhr:
            # All Phase D methods (M2, M5) strictly read within-condition pairs -> 17x-136x faster with identical Debiased Sinkhorn & full R=10 across N=128..2048!
            r_build = 40 if (n_v == base["N"] and m_v == base["M"] and h_v == base["H"]) else max(int(base["R"]), int(r_v))
            bkey = (n_v, m_v, h_v)
            if bkey not in bundle_cache:
                n_tr_g = max(2, n_v // apg)
                bundle_cache[bkey] = build_v221_dataset_bundle(
                    mechanism=mech,
                    dependency_mode=cfg["dependency_mode"],
                    history_length=h_v,
                    prediction_length=24,
                    n_train_groups=n_tr_g,
                    n_val_groups=int(cfg["n_val_groups"]),
                    n_test_groups=int(cfg["n_test_groups"]),
                    anchors_per_group=apg,
                    mc_per_rep=m_v,
                    n_reps=r_build,
                    mc_test_ref=int(cfg["mc_test_ref"]),
                    distance_backend=backend,
                    sinkhorn_reg=reg,
                    seed=42,
                    within_condition_pairs_only=True,
                )
                print(f"    [Phase D | {mech}] built bundle N={n_v}, M={m_v}, H={h_v}, R={r_build} ({time.perf_counter()-t0:.1f}s)", flush=True)
            ub = bundle_cache[bkey]

            # Evaluate M1_global_hard, M2_within_hard (single & ensemble mean for R sweep), and M5_selective_within
            methods_here = ["M2_within_hard", "M5_selective_within"]
            if n_v == base["N"] and m_v == base["M"] and h_v == base["H"]:
                methods_here.append("M2_within_ens_mean")

            for m_tag in methods_here:
                use_ens = m_tag == "M2_within_ens_mean"
                actual_m = "M2_within_hard" if use_ens else m_tag
                sp_l, kd_l, pw_l, lw_l, rt_l = [], [], [], [], []
                for s in seeds:
                    rdir = ckpt_root / mech / f"N{n_v}_M{m_v}_H{h_v}_R{r_v}" / m_tag / f"seed_{s}"
                    res = train_and_eval_v221(
                        ub, cfg, actual_m, seed=s, run_dir=rdir, input_mode=cfg["input_mode"],
                        selective_tau=tau, use_ensemble_mean_dist=use_ens, n_reps_use=min(r_v, ub.n_reps), resume=True,
                    )
                    sp_l.append(float(res["test"]["within_c_spearman"]))
                    kd_l.append(float(res["test"]["within_c_kendall"]))
                    pw_l.append(float(res["test"]["within_c_pairwise_acc"]))
                    lw_l.append(float(res["test"].get("within_c_local_w1@3", float("nan"))))
                    rt_l.append(float(res["runtime"]["total_sec"]))
                res_cache[(n_v, m_v, h_v, r_v, m_tag)] = {
                    "within_c_spearman_mean": float(np.nanmean(sp_l)),
                    "within_c_spearman_std": float(np.nanstd(sp_l, ddof=1)) if len(sp_l) > 1 else 0.0,
                    "within_c_kendall_mean": float(np.nanmean(kd_l)),
                    "within_c_pairwise_acc_mean": float(np.nanmean(pw_l)),
                    "within_c_local_w1@3_mean": float(np.nanmean(lw_l)),
                    "runtime_sec_mean": float(np.nanmean(rt_l)),
                }

        # Emit clean rows per sweep
        for sname, n_v, m_v, h_v, r_v in sweep_jobs:
            for m_tag in ("M2_within_hard", "M5_selective_within", "M2_within_ens_mean"):
                if (n_v, m_v, h_v, r_v, m_tag) in res_cache:
                    se_rows.append(
                        {
                            "mechanism": mech,
                            "sweep": sname,
                            "distance_backend": backend,
                            "N": n_v,
                            "M": m_v,
                            "H": h_v,
                            "R": r_v,
                            "method": m_tag,
                            **res_cache[(n_v, m_v, h_v, r_v, m_tag)],
                        }
                    )

        # Fixed History Identifiability Table across H in {12, 24, 48, 96} using true Oracle Mixture W1 (NO Posterior MDS!)
        for h_v in cfg["sweeps"]["H_values"]:
            ub = bundle_cache[(int(base["N"]), int(base["M"]), int(h_v))]
            p_diag = compute_posterior_calibration_metrics(ub.test.posterior, ub.test.true_state)
            # Compare Posterior Euclidean & Posterior Hellinger against true Test Oracle Mixture W1
            d_euc = posterior_euclidean_matrix(ub.test.posterior)
            d_hel = posterior_hellinger_matrix(ub.test.posterior)
            g_euc = compute_v221_geometry_metrics(ub.test.posterior, ub.test.dist_matrix, ub.test.group_id, compute_local_w1=False)
            g_hel = compute_v221_geometry_metrics(np.sqrt(np.clip(ub.test.posterior, 0.0, 1.0)), ub.test.dist_matrix, ub.test.group_id, compute_local_w1=False)
            m2_sp = res_cache[(int(base["N"]), int(base["M"]), int(h_v), int(base["R"]), "M2_within_hard")]["within_c_spearman_mean"]
            m5_sp = res_cache[(int(base["N"]), int(base["M"]), int(h_v), int(base["R"]), "M5_selective_within")]["within_c_spearman_mean"]
            # Within-C Oracle Mixture W1 signal spread (mean within-C std of true Mixture W1)
            iu, ju = np.triu_indices(len(ub.test.group_id), k=1)
            w_mask = ub.test.group_id[iu] == ub.test.group_id[ju]
            mix_w1_std = float(np.std(ub.test.dist_matrix[iu[w_mask], ju[w_mask]]))
            hist_rows.append(
                {
                    "mechanism": mech,
                    "H": int(h_v),
                    **p_diag,
                    "oracle_mixture_w1_within_std": mix_w1_std,
                    "post_euc_within_c_spearman": g_euc["within_c_spearman"],
                    "post_hel_within_c_spearman": g_hel["within_c_spearman"],
                    "fdar_M2_within_c_spearman": m2_sp,
                    "fdar_M5_within_c_spearman": m5_sp,
                }
            )

        # Empirical sub-Gaussian ranking error tail check strictly on within-condition triplets (R=40 baseline bundle)
        ub_base = bundle_cache[(int(base["N"]), int(base["M"]), int(base["H"]))]
        if ub_base.train.dist_reps is not None:
            ref_mean = ub_base.train.dist_reps.mean(axis=0)
            tail_c = empirical_ranking_tail_check(
                ub_base.train.dist_reps, ref_mean, n_triplets=3000, seed=42, group_ids=ub_base.train.group_id
            )
            tail_rows.append({"mechanism": mech, "M": int(base["M"]), "R": int(ub_base.train.dist_reps.shape[0]), **tail_c})

        print(f"  [Phase D | {mech}] done ({time.perf_counter()-t0:.1f}s)", flush=True)

    pd.DataFrame(se_rows).to_csv(rep_dir / "sample_efficiency_nmhr.csv", index=False)
    pd.DataFrame(hist_rows).to_csv(rep_dir / "history_identifiability_fixed.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(rep_dir / "ranking_tail_empirical_check.csv", index=False)
    print(f"[Phase D] Complete in {time.perf_counter()-t0:.1f}s! Reports saved in {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
