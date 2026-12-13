"""Audit the sibling R1 rerun against this checkout's frozen V2.3 inputs."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from experiments.v2_3_2_theory_validation.common import ALLOC, NAMES, ROBUSTNESS, old_panel
from experiments.v2_3_2_theory_validation.reference_loader import refined


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = ROOT.parent / "FDG-Net-v2.3.2-r1"
    if not (source / "outputs/trusted_r1").is_dir():
        source = ROOT
    archive = source / "outputs/trusted_r1"
    plan = source / "configs/trusted_r1/plan.json"
    runner = source / "experiments/trusted_r1/run.py"
    meta = json.loads((archive / "frozen.json").read_text())
    assert sha(plan) == meta["plan_sha256"]
    assert sha(archive / "pilot.csv") == meta["pilot_sha256"]
    assert sha(ROOT / "configs/V2.3/factorial.yaml") == meta["original_design_sha256"]
    assert {p.stem for p in (archive / "panels").glob("*.npz")} == set(NAMES)
    signature = sha(plan) + sha(runner) + sha(ROBUSTNESS / "budget/allocation.json") + str(meta["selected_cap"])
    rows = []
    roots = set()
    for name, ident in NAMES.items():
        path = archive / "panels" / f"{name}.npz"
        info = json.loads(path.with_suffix(".json").read_text())
        assert all(info[k] == v for k, v in ident.items())
        assert info["signature"] == signature and sha(path) == info["sha256"]
        assert sha(old_panel(name)) == info["base_sha256"]
        assert sha(ROBUSTNESS / "oracle/panels" / path.name) == info["refined_sha256"]
        with np.load(path) as data, np.load(old_panel(name)) as baseline:
            assert str(data["signature"]) == signature
            np.testing.assert_array_equal(data["allocation"], ALLOC)
            steps, residual = data["em_iterations"], data["em_final_change"]
            assert steps.shape == residual.shape == (4, 24)
            assert steps.min() >= 1 and steps.max() <= meta["selected_cap"]
            assert data["em_converged"].all() and residual.max() <= 1e-4
            np.testing.assert_array_equal(residual, data["em_last_change"].max(axis=1))
            assert int(steps.max()) == info["max_steps"] and float(residual.max()) == info["max_change"]
            assert int((~data["converged_cap100"]).sum()) == info["failed100"]
            np.testing.assert_allclose(data["fitted_weights"].sum(axis=-1), 1., atol=1e-10)
            for key, n in [("V_raw", 28), ("within_offdiag", 8), ("diagonal", 8)]:
                x = data[key]
                assert x.shape == (20, 24, 5, n) and np.isfinite(x).all()
            for key in ["history_stream_roots", "future_stream_roots"]:
                np.testing.assert_array_equal(data[key], baseline[key])
                roots.update(data[key].ravel())
            level, target, gaps, stable, bins = refined(name, baseline)
            for key, arr in [("reference_distance", target), ("reference_gap", gaps), ("stable", stable), ("bins", bins)]:
                np.testing.assert_array_equal(data[key], arr)
            np.testing.assert_array_equal(np.bincount(bins), [42] * 4)
            n_conditions = len(np.unique(baseline["conditions"], axis=0))
            rows.append(dict(name=name, **ident, distinct_conditions=n_conditions, level=level,
                             sha256=info["sha256"], old_sha256=info["base_sha256"],
                             refined_sha256=info["refined_sha256"], failed_cap100=info["failed100"],
                             failed_cap300=int((~data["em_converged"]).sum()),
                             max_steps=int(steps.max()), max_residual=float(residual.max())))
    assert len(roots) == len(NAMES) * 8 * 25
    with (HERE / "r1_panels.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(sha="990ad140e35d7abffd3488e85932e2ba1d188fb0", panels=len(rows),
                  trusted_r1_runner_sha256=sha(runner), pilot_and_config_verified=True,
                  actual_grid_cells=len(rows) * len(ALLOC), fits=len(rows) * 4 * 24,
                  max_steps=max(x["max_steps"] for x in rows), unique_history_future_roots=len(roots),
                  max_residual=max(x["max_residual"] for x in rows),
                  failed_cap100=sum(x["failed_cap100"] for x in rows),
                  failed_cap300=sum(x["failed_cap300"] for x in rows),
                  unique_condition_counts=sorted({x["distinct_conditions"] for x in rows}),
                  manifest_sha256=sha(HERE / "r1_panels.csv"))
    (HERE / "r1_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
