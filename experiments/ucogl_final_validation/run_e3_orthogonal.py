"""Run independent, source-matched BCE contrasts with a fixed loss scale."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import time

import pandas as pd
import torch
import yaml

from fdgnet.ucogl.trainer import build_ucogl_dataset_bundle, train_and_eval_ucogl
from fdgnet.utils.config import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("e3_orthogonal", "e3_partitioned", "e3_fixed_epochs"), default="e3_orthogonal")
    parser.add_argument("mechanisms", nargs="*")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    config_root = PROJECT_ROOT / "configs/ucogl_final_validation"
    report_root = PROJECT_ROOT / "reports/ucogl_final_validation"
    base_path = config_root / "e3_comparison.yaml"
    study_path = config_root / f"{args.study}.yaml"
    selection_path = report_root / "e3_comparison/e3_selected_hyperparams_val_only.json"
    base = yaml.safe_load(base_path.read_text())
    study = yaml.safe_load(study_path.read_text())
    selection = json.loads(selection_path.read_text())
    cfg = {**base, "loss": {**base["loss"], **study["loss"]},
           "training": {**base["training"], **study.get("training", {})}}
    source_files = [base_path, study_path, selection_path, PROJECT_ROOT / "experiments/ucogl_final_validation/run_e3_orthogonal.py"]
    source_files.extend(sorted((PROJECT_ROOT / "fdgnet/ucogl").glob("*.py")))
    fingerprint = hashlib.sha256(b"".join(path.read_bytes() for path in source_files)).hexdigest()
    run_root = PROJECT_ROOT / "outputs/ucogl_final_validation/runs" / args.study / fingerprint[:16]
    out_dir = report_root / args.study
    out_dir.mkdir(parents=True, exist_ok=True)
    mechanisms = args.mechanisms or study["mechanisms"]
    parameters = {k: float(selection[k]) for k in ("tau_temp", "gamma", "delta", "selective_tau")}
    for mechanism in mechanisms:
        if mechanism not in study["mechanisms"]:
            parser.error(f"Mechanism {mechanism} is outside the frozen protocol.")
        rows = []
        for ds in study["data_seeds"]:
            bundle = build_ucogl_dataset_bundle(
                mechanism=mechanism, task_mode=study["task_mode"], data_seed=ds,
                metric=base["primary_metric"], traj_alphas=tuple(base["traj_alphas"]),
                **{**base["dataset"], **study.get("dataset", {})},
            )
            for method in study["methods"]:
                for seed in study["train_seeds"]:
                    run_dir = run_root / mechanism / f"ds_{ds}" / method / f"ts_{seed}"
                    base_method = method.removesuffix("_ensemble")
                    run = train_and_eval_ucogl(
                        bundle, cfg, base_method, train_seed=seed, run_dir=run_dir, **parameters,
                        point_dist_source="ensemble" if base_method != method else "pooled",
                        compute_local_w1=False, save_all_triplet_labels=method == "UCOGL",
                    )
                    actual_epochs = int(pd.read_csv(run_dir / "train_history.csv").epoch.max())
                    if args.study == "e3_fixed_epochs" and actual_epochs != cfg["training"]["epochs"]:
                        raise RuntimeError(f"Expected fixed epoch budget in {run_dir}, got {actual_epochs}")
                    rows.append({
                        "mechanism": mechanism, "method": method, "data_seed": ds, "train_seed": seed,
                        "total_mc_budget": run["total_mc_budget"], "best_epoch": run["best_epoch"],
                        "epochs_executed": actual_epochs,
                        **{metric: run["test"][metric] for metric in (
                            "within_c_spearman", "within_c_kendall", "within_c_pairwise_acc",
                            "within_c_precision@3", "within_c_precision@5", "within_c_local_dist@3",
                        )},
                        **run["telemetry"],
                    })
            temporary = out_dir / f"{mechanism}.tmp"
            pd.DataFrame(rows).to_csv(temporary, index=False)
            temporary.replace(out_dir / f"{mechanism}.csv")
            print(f"[E3 orthogonal] {mechanism} data seed {ds} complete ({time.perf_counter()-clock:.1f}s)", flush=True)
        manifest = {
            "status": "completed", "mechanism": mechanism, "config": study,
            "validation_only_hyperparameters": parameters, "source_fingerprint": fingerprint,
            "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
            "start_utc": started.isoformat(), "end_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"},
            "runs": len(rows), "output": f"{mechanism}.csv", "run_directory": str(run_root.relative_to(PROJECT_ROOT)),
        }
        (out_dir / f"manifest_{mechanism}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
