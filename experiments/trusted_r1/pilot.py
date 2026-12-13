"""Choose an EM cap on separate pilot data, without inspecting any test metrics."""
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.v2_3_2_theory_validation.common import ROOT, OLD, write_csv, write_json, utc
from experiments.v2_3_finite_sample_geometry.estimation import fit_weights, historical_likelihoods
from experiments.v2_3_finite_sample_geometry.oracle import panel

OUT = ROOT / "outputs/trusted_r1"
SPEC = ROOT / "configs/trusted_r1/plan.json"
PLAN = json.loads(SPEC.read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def pilot_one(key):
    family, dimension, seed = key
    bank = panel(*key, OLD)
    likelihood = historical_likelihoods(bank, max(OLD["M"]), OLD["B"])
    records = []
    for m in OLD["M"]:
        for cap in PLAN["iteration_caps"]:
            fit = fit_weights(likelihood[:, :, :m], dict(OLD["EM"], max_iterations=cap))
            for b, (step, residual, ok) in enumerate(zip(fit.iterations, fit.final_change, fit.converged)):
                records.append(dict(mechanism=family, dimension=dimension, data_seed=seed, M=m, b=b,
                                    cap=cap, steps=step, residual=residual, converged=ok))
    return records


def main():
    assert OLD["EM"]["tolerance"] == PLAN["pilot_tolerance"]
    start = utc()
    keys = [(f, PLAN["pilot_dimension"], s) for s in PLAN["pilot_seeds"] for f in OLD["mechanisms"]]
    keys.extend(("student_t", d, s) for s in PLAN["pilot_seeds"]
                for d in PLAN["pilot_extra_student_t_dimensions"])
    assert all(s > OLD["last_seed"] for _, _, s in keys)
    with ProcessPoolExecutor(max_workers=5) as pool:
        frame = pd.DataFrame([r for records in pool.map(pilot_one, keys) for r in records])
    dest = OUT / "pilot.csv"
    write_csv(dest, frame)
    summaries = frame.groupby("cap").agg(n=("b","size"), converged=("converged","sum"),
                                          max_steps=("steps","max"), max_residual=("residual","max"))
    print(summaries.to_string())
    chosen = summaries[summaries.converged == summaries.n]
    if chosen.empty or not np.isfinite(frame.residual).all():
        raise RuntimeError("No admissible pilot EM cap")
    data = dict(start_utc=start, end_utc=utc(), pilot_panels=len(keys), selected_cap=int(chosen.index.min()),
                summary=summaries.reset_index().to_dict("records"), plan_sha256=digest(SPEC),
                pilot_sha256=digest(dest), original_design_sha256=digest(ROOT / PLAN["design"]))
    write_json(OUT / "frozen.json", data)


if __name__ == "__main__":
    main()
