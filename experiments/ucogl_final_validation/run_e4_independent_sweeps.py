"""Repeat each remaining E4 axis with partitioned RNG and matched reference settings."""

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mechanism", choices=("gaussian_var", "gaussian_coupling"))
    args = parser.parse_args()
    mech = args.mechanism
    started = datetime.now(timezone.utc)
    clock = time.perf_counter()
    configs = PROJECT_ROOT / "configs/ucogl_final_validation"
    reports = PROJECT_ROOT / "reports/ucogl_final_validation"
    base_path = configs / "e4_generalization.yaml"
    fixed_path = configs / "e4_fixed_A.yaml"
    focused_path = configs / "e4_independent_sweeps.yaml"
    selection_path = reports / "e3_comparison/e3_selected_hyperparams_val_only.json"
    base_cfg, fixed, focused = (yaml.safe_load(path.read_text()) for path in (base_path, fixed_path, focused_path))
    trained = {**base_cfg, "loss": {**base_cfg["loss"], "normalize_scales": False, "normalize_rank_weights": False}}
    base = base_cfg["base"]
    hp = {key: val for key, val in json.loads(selection_path.read_text()).items() if key in ("tau_temp", "gamma", "delta")}
    paths = [base_path, fixed_path, focused_path, selection_path, PROJECT_ROOT / "experiments/ucogl_final_validation/run_e4_independent_sweeps.py"]
    paths.extend(sorted((PROJECT_ROOT / "fdgnet/ucogl").glob("*.py")))
    fingerprint = hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()
    run_root = PROJECT_ROOT / "outputs/ucogl_final_validation/runs/e4_independent_sweeps" / fingerprint[:16] / mech
    out = reports / "e4_independent_sweeps"
    out.mkdir(parents=True, exist_ok=True)
    methods = ("M2_within_hard", "A2_soft_bce", "UCOGL")
    records = []
    for ds in fixed["data_seeds"]:
        common = {
            "mechanism": mech, "task_mode": base_cfg["task_mode"], "metric": base_cfg["primary_metric"],
            "traj_alphas": tuple(base_cfg["traj_alphas"]), "n_val_groups": base["n_val_groups"],
            "n_test_groups": base["n_test_groups"], "anchors_per_group": base["A"], "mc_test_ref": base["mc_test_ref"],
            "data_seed": ds, "within_condition_pairs_only": True, "evaluation_anchors_per_group": fixed["evaluation_A"],
            "rng_scheme": "partitioned_v2",
        }
        panel = build_ucogl_dataset_bundle(**common, n_train_groups=base["G"], history_length=base["H"],
                                          n_reps=base["R"], mc_per_rep=base["M"])
        for axis, change in focused["contrasts"].items():
            settings = {**base, **change}
            g, h, r, m = [settings[key] for key in ("G", "H", "R", "M")]
            bundle = build_ucogl_dataset_bundle(**common, n_train_groups=g, history_length=h, n_reps=r, mc_per_rep=m)
            if h == base["H"]:
                np.testing.assert_array_equal(panel.test.history_raw, bundle.test.history_raw)
                np.testing.assert_array_equal(panel.test.condition_raw, bundle.test.condition_raw)
                np.testing.assert_array_equal(panel.validation.history_raw, bundle.validation.history_raw)
                bundle = replace(bundle, test=replace(bundle.test, dist_pooled=panel.test.dist_pooled))
            for method in methods:
                for ts in fixed["train_seeds"]:
                    result = train_and_eval_ucogl(bundle, trained, method, train_seed=ts,
                                                 run_dir=run_root / f"ds_{ds}" / axis / method / f"ts_{ts}",
                                                 compute_local_w1=False, **hp)
                    records.append({"sweep": axis, "mechanism": mech, "method": method, "data_seed": ds, "train_seed": ts,
                                    "G": g, "A": base["A"], "N": g * base["A"], "H": h, "R": r, "M": m, "total_B": r * m,
                                    "patch_size": result["patch_size"], **{key: result["test"][key] for key in (
                                        "within_c_spearman", "within_c_kendall", "within_c_local_dist@3")}})
        temp = out / f"{mech}.tmp"
        pd.DataFrame(records).to_csv(temp, index=False)
        temp.replace(out / f"{mech}.csv")
        print(f"[E4 independent] {mech} data seed {ds} complete ({time.perf_counter()-clock:.1f}s)", flush=True)
    manifest = {"status": "completed", "mechanism": mech, "runs": len(records), "config": focused, "seeds": fixed,
                "source_fingerprint": fingerprint, "start_utc": started.isoformat(),
                "end_utc": datetime.now(timezone.utc).isoformat(), "run_directory": str(run_root.relative_to(PROJECT_ROOT)),
                "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}}
    (out / f"manifest_{mech}.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
