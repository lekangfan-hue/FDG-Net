"""Final acceptance gate and reproducible run manifest."""
import hashlib
import json
import platform
import unittest

import numpy as np
import pandas as pd
import torch

from .common import CONFIG, KEY, NAMES, OBJECTIVE, OUT, PLAN, SEEDS, done, git, guard, require, write_json
from .tests import TheoryChecks


def main():
    guard()
    for phase in ("audit","reproduce","smoke","reconstruct","decomposition","bounds","tails","analysis","figures"):
        require(phase)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TheoryChecks))
    if not result.wasSuccessful():
        raise RuntimeError("V2.3.2 theory acceptance tests did not pass")
    r=pd.read_csv(OUT/"baseline_reproduction.csv")
    assert r.passed.all()
    energy=pd.read_csv(OUT/"energy_v_u_comparison.csv")
    var=pd.read_csv(OUT/"variance_decomposition.csv")
    assert len(energy)==len(var)==len(NAMES)*20
    assert energy.correction_identity_max_abs.max()<1e-12 and energy.gap_identity_max_abs.max()<1e-12
    assert var.pooled_identity_max_abs.max()<1e-12
    assert (var.groupby(KEY).size()==20).all()
    assert len(list((OUT/"triplet_components").glob("*.npz")))==len(NAMES)
    bounds=pd.read_csv(OUT/"probability_bounds.csv")
    assert bounds[bounds.scope=="all"].n_seeds.eq(len(SEEDS)).all()
    assert set(bounds.mechanism)==set(PLAN["mechanisms"])
    frames=pd.read_csv(OUT/"mr_interaction.csv")
    assert frames[frames.scope=="macro"].n_seeds.eq(len(SEEDS)).all()
    h=pd.read_csv(OUT/"figures/05_gap_bound.csv")
    assert h.n_seeds.eq(len(SEEDS)).all()
    for fmt in ("png","pdf"):
        assert len(list((OUT/"figures").glob(f"*.{fmt}")))==7
    records=[json.loads(p.read_text()) for p in sorted((OUT/"reconstruction").glob("*.json"))]
    assert len(records)==400
    assert sum(sig["max_abs_error"]>PLAN["reconstruction"]["abs_tolerance"] or
               sig["max_relative_error"]>PLAN["reconstruction"]["relative_tolerance"] for sig in records)==0
    done("verify",tests=result.testsRun,panels=len(NAMES))
    code=[CONFIG,*sorted(CONFIG.parents[2].glob("experiments/v2_3_2_theory_validation/*.py"))]
    write_json(OUT/"manifest.json",dict(experiment_id="FDG-Net V2.3.2",branch=OBJECTIVE,
                 git_commit_at_run=git("rev-parse","HEAD"),protected_base=PLAN["base_commit"],v2_3_base=PLAN["v2_3_commit"],
                 config_path="configs/V2.3.2/theory_validation.yaml",data_seeds=list(SEEDS),
                 statistical_unit="independent data seed",completed=True,
                 environment=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__),
                 device=sorted({x["device_name"] for x in records}),reconstructed_panels=len(records),
                 replay_seconds_sum=sum(x["elapsed_seconds"] for x in records),
                 max_replay_absolute_error=max(x["max_abs_error"] for x in records),
                 max_replay_relative_error=max(x["max_relative_error"] for x in records),
                 failed_runs=sorted(p.name for p in (OUT/"failures").glob("*.json")),
                 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
                 output_files=[str(p.relative_to(OUT)) for p in sorted(OUT.rglob("*")) if p.is_file()]))
    print("Verified all archive gates, 400 panels, 8,000 paired cells and 10 unit checks.",flush=True)


if __name__=="__main__":
    main()
