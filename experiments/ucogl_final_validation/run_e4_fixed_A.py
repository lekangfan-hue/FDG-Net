"""Repeat only the training-anchor sweep with a common held-out anchor panel."""

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.ucogl.trainer import build_ucogl_dataset_bundle, train_and_eval_ucogl
from fdgnet.utils.config import PROJECT_ROOT


def main() -> None:
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    configs = PROJECT_ROOT / "configs/ucogl_final_validation"
    reports = PROJECT_ROOT / "reports/ucogl_final_validation"
    config_path = configs / "e4_generalization.yaml"
    fixed_path = configs / "e4_fixed_A.yaml"
    selection_path = reports / "e3_comparison/e3_selected_hyperparams_val_only.json"
    old = yaml.safe_load(config_path.read_text())
    fixed = yaml.safe_load(fixed_path.read_text())
    base = old["base"]
    cfg = {**old, "loss": {**old["loss"], "normalize_scales": False, "normalize_rank_weights": False}}
    selected = json.loads(selection_path.read_text())
    hp = {k: float(selected[k]) for k in ("tau_temp", "gamma", "delta")}
    sources = [config_path, fixed_path, selection_path, PROJECT_ROOT / "experiments/ucogl_final_validation/run_e4_fixed_A.py"]
    sources.extend(sorted((PROJECT_ROOT / "fdgnet/ucogl").glob("*.py")))
    fingerprint = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    run_root = PROJECT_ROOT / "outputs/ucogl_final_validation/runs/e4_fixed_A" / fingerprint[:16]
    out = reports / "e4_fixed_A"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    methods = ("M2_within_hard", "A2_soft_bce", "UCOGL")
    for mech in old["mechanisms"]:
        for ds in fixed["data_seeds"]:
            settings = {
                "mechanism": mech, "task_mode": old["task_mode"], "metric": old["primary_metric"],
                "traj_alphas": tuple(old["traj_alphas"]), "history_length": base["H"],
                "n_train_groups": base["G"], "n_val_groups": base["n_val_groups"],
                "n_test_groups": base["n_test_groups"], "n_reps": base["R"], "mc_per_rep": base["M"],
                "mc_test_ref": base["mc_test_ref"], "data_seed": ds, "within_condition_pairs_only": True,
                "evaluation_anchors_per_group": fixed["evaluation_A"], "rng_scheme": "partitioned_v2",
            }
            panel = build_ucogl_dataset_bundle(anchors_per_group=fixed["reference_scale_training_A"], **settings)
            for a in fixed["training_A"]:
                run = panel if a == fixed["reference_scale_training_A"] else build_ucogl_dataset_bundle(anchors_per_group=a, **settings)
                for actual, reference in ((run.validation, panel.validation), (run.test, panel.test)):
                    np.testing.assert_array_equal(actual.history_raw, reference.history_raw)
                    np.testing.assert_array_equal(actual.condition_raw, reference.condition_raw)
                run = replace(run, test=replace(run.test, dist_pooled=panel.test.dist_pooled))
                for method in methods:
                    for ts in fixed["train_seeds"]:
                        rd = run_root / mech / f"ds_{ds}" / f"A{a}" / method / f"ts_{ts}"
                        result = train_and_eval_ucogl(run, cfg, method, train_seed=ts, run_dir=rd,
                                                      compute_local_w1=False, **hp)
                        records.append({"sweep": "sweep_A", "mechanism": mech, "method": method,
                                        "data_seed": ds, "train_seed": ts, "A": a, "N": a * base["G"],
                                        "G": base["G"], "H": base["H"], "M": base["M"], "R": base["R"],
                                        **{key: result["test"][key] for key in (
                                            "within_c_spearman", "within_c_kendall", "within_c_local_dist@3")}})
            temp = out / "raw.tmp"
            pd.DataFrame(records).to_csv(temp, index=False)
            temp.replace(out / "raw.csv")
            print(f"[E4 fixed A] {mech} data seed {ds} complete ({time.perf_counter()-clock:.1f}s)", flush=True)
    manifest = {"status": "completed", "config": fixed, "runs": len(records), "source_fingerprint": fingerprint,
                "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                "start_utc": started.isoformat(), "end_utc": datetime.now(timezone.utc).isoformat(),
                "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"},
                "output": "raw.csv", "run_directory": str(run_root.relative_to(PROJECT_ROOT))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
