"""Recover the frozen V2.3.1 geometry and check the published error rate."""
import json
import numpy as np
import pandas as pd

from fdgnet.mc_pos.soft_ordinal import half_vote
from experiments.v2_3_finite_sample_geometry.estimation import margins
from experiments.v2_3_finite_sample_geometry.metrics import BUCKETS
from experiments.v2_3_1_robustness.analysis import new_references, stable_gaps
from .common import NAMES, OUT, PLAN, ROBUSTNESS, done, old_panel, require, write_csv


def refined(name, raw):
    path=ROBUSTNESS/"oracle/panels"/f"{name}.npz"
    attempts=json.loads(path.with_suffix(".json").read_text())["attempts"]
    available=list(new_references(path,raw["reference_distance"]))
    valid=[result for result,record in zip(available,attempts) if record["passed"]]
    if not valid:
        raise RuntimeError(f"No archived passing reference level for {name}")
    level,reference,streams=valid[-1]
    if NAMES[name]["mechanism"] in ("gaussian","gaussian_mixture") and level!="Q512":
        raise RuntimeError(f"512-point quadrature missing for {name}")
    gap,stable,bins=stable_gaps(raw,reference,streams)
    return level,reference,gap,stable,bins


def half_error(estimated, true):
    vote, target = half_vote(estimated), half_vote(true)
    return 1 - vote*target - (1-vote)*(1-target)


def reproduce():
    require("audit")
    rows=[]
    for name,identity in NAMES.items():
        with np.load(old_panel(name)) as raw:
            level,_,gap,stable,bins=refined(name,raw)
            idx=np.flatnonzero((raw["allocation"]==[128,128]).all(axis=1))
            error=half_error(margins(raw["distance"][int(idx[0])],raw["triplet_left"],raw["triplet_right"]),gap)
            for i,tag in enumerate(BUCKETS):
                for desc,keep in ((tag,bins==i),("Stable "+tag,(bins==i)&stable)):
                    if keep.any():
                        rows.append(dict(**identity,reference_level=level,gap=desc,triplets=int(keep.sum()),
                                         half_tie_error=float(error[...,keep].mean())))
    by_seed=pd.DataFrame(rows)
    write_csv(OUT/"baseline_reproduction_by_seed.csv",by_seed)
    observed=by_seed.groupby(["data_seed","gap"]).half_tie_error.mean().groupby("gap").mean()*100
    values=pd.DataFrame([dict(gap=k,error_percent=observed[k],expected_percent=v,
                              passed=round(observed[k],2)==v) for k,v in PLAN["reproduction"].items()])
    write_csv(OUT/"baseline_reproduction.csv",values)
    if not values.passed.all():
        raise RuntimeError(f"Published baseline failed to reproduce:\n{values}")
    done("reproduce",metrics=values[["gap","error_percent"]].to_dict("records"))
    print(values.to_string(index=False),flush=True)
