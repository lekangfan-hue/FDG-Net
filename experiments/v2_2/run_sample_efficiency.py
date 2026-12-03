"""Phase 3b runner: Sample efficiency study separating training anchors N and MC future draws M."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.training.sample_efficiency import min_n_reaching_threshold
from fdgnet.v2_2.training.v22_trainer import build_v22_uncertainty_bundle, run_v22_model


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2/sample_efficiency.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2/phase_3"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_dir = PROJECT_ROOT / "outputs/v2_2/phase_3/sample_efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in cfg["seeds"]]
    apg = int(cfg["anchors_per_group"])
    t0 = time.perf_counter()

    # Build deduplicated (N, M) representative grid
    grid = []
    for n_val in cfg["n_sweep_anchor_counts"]:
        grid.append(("sweep_N", int(n_val), int(cfg["n_sweep_fixed_m"])))
    for m_val in cfg["m_sweep_mc_counts"]:
        grid.append(("sweep_M", int(cfg["m_sweep_fixed_n"]), int(m_val)))
    unique_nm = sorted(set((n, m) for _, n, m in grid))

    rows: List[Dict[str, Any]] = []
    min_n_summary: Dict[str, Dict[str, Any]] = {}

    for o_name in cfg["oracles"]:
        print(f"[Sample Efficiency] Oracle={o_name} | unique (N,M) points={len(unique_nm)}", flush=True)
        point_cache: Dict[tuple[int, int, str], Dict[str, float]] = {}

        for n_val, m_val in unique_nm:
            n_tr_groups = max(1, n_val // apg)
            ub = build_v22_uncertainty_bundle(
                oracle_name=o_name,
                dependency_mode=cfg["dependency_mode"],
                n_train_groups=n_tr_groups,
                n_val_groups=int(cfg["n_val_groups"]),
                n_test_groups=int(cfg["n_test_groups"]),
                anchors_per_group=apg,
                mc_train=m_val,
                mc_val=min(m_val, 128),
                mc_test=int(cfg["mc_test"]),
                n_train_reps=int(cfg["n_train_reps"]),
                n_val_reps=int(cfg["n_val_reps"]),
                seed=42,
            )

            for mname in ("M2_token_hard_rank", "M4_token_wsoft_rank"):
                sp, kd, p3, lw, rt = [], [], [], [], []
                for s in seeds:
                    rdir = out_dir / o_name / f"N{n_val}_M{m_val}" / mname / f"seed_{s}"
                    res = run_v22_model(ub, cfg, mname, seed=s, run_dir=rdir, resume=True)
                    sp.append(float(res["test"]["pooled_within_c_spearman"]))
                    kd.append(float(res["test"]["pooled_within_c_kendall"]))
                    p3.append(float(res["test"]["within_c_precision@3"]))
                    lw.append(float(res["test"]["within_c_local_w1@3"]))
                    rt.append(float(res["runtime"]["total_sec"]))
                point_cache[(n_val, m_val, mname)] = {
                    "spearman_mean": float(np.nanmean(sp)),
                    "spearman_std": float(np.nanstd(sp, ddof=1)),
                    "kendall_mean": float(np.nanmean(kd)),
                    "p3_mean": float(np.nanmean(p3)),
                    "local_w1_3_mean": float(np.nanmean(lw)),
                    "train_time_sec": float(np.nanmean(rt)),
                    "dist_backend": ub.dist_backend,
                }
            print(
                f"  [{o_name} N={n_val} M={m_val}] M2(Hard)={point_cache[(n_val, m_val, 'M2_token_hard_rank')]['spearman_mean']:.4f} | "
                f"M4(WSoft)={point_cache[(n_val, m_val, 'M4_token_wsoft_rank')]['spearman_mean']:.4f}",
                flush=True,
            )

        for slice_name, n_val, m_val in grid:
            for mname in ("M2_token_hard_rank", "M4_token_wsoft_rank"):
                rows.append(
                    {
                        "oracle": o_name,
                        "slice": slice_name,
                        "n_train": n_val,
                        "mc_train": m_val,
                        "method": mname,
                        **point_cache[(n_val, m_val, mname)],
                    }
                )

        # Compute minimum N to reach target threshold at fixed M=64
        thr = float(cfg["thresholds"][o_name])
        ns = [int(x) for x in cfg["n_sweep_anchor_counts"]]
        m_fix = int(cfg["n_sweep_fixed_m"])
        min_n_summary[o_name] = {
            "threshold": thr,
            "M2_token_hard_rank_min_N": min_n_reaching_threshold(
                ns, [point_cache[(n, m_fix, "M2_token_hard_rank")]["spearman_mean"] for n in ns], thr
            ),
            "M4_token_wsoft_rank_min_N": min_n_reaching_threshold(
                ns, [point_cache[(n, m_fix, "M4_token_wsoft_rank")]["spearman_mean"] for n in ns], thr
            ),
        }

    df = pd.DataFrame(rows)
    df.to_csv(rep_dir / "sample_efficiency.csv", index=False)
    (out_dir / "sample_efficiency_summary.json").write_text(
        json.dumps({"total_sec": round(time.perf_counter() - t0, 2), "min_n_summary": min_n_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"[Sample Efficiency] Done in {time.perf_counter()-t0:.1f}s | min_N={min_n_summary}", flush=True)


if __name__ == "__main__":
    main()
