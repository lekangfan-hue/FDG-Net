"""Validate the formal archive and publish a machine-readable run index."""

import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch

from experiments.v2_3_finite_sample_geometry.oracle import role_seed
from .common import ALLOCATIONS, BASE, CFG_PATH, OLD_CONFIG, OUT, PLAN, destination, guard, json_write, metadata, panels


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    guard()
    expected = list(panels())
    identities = {p.name for p in expected}
    stages = ("em","oracle","budget")
    for stage in stages:
        observed = {p.name for p in (OUT/stage/"panels").glob("*.npz")}
        if observed != identities:
            raise RuntimeError(f"{stage} does not cover all expected baseline identities")
    total_fits = 0
    unconverged = dict(V2_3=0)
    ref_roots, timing_count = set(), 0
    b = OLD_CONFIG["B"]
    cut = OLD_CONFIG["EM"]["tolerance"]
    references_failed = 0
    for path in expected:
        with np.load(path) as base, np.load(destination("em",path)) as em, np.load(destination("oracle",path)) as oracle:
            assert np.array_equal(base["allocation"],ALLOCATIONS)
            assert np.array_equal(em["cap300_weights"],em["cap500_weights"])
            assert np.array_equal(em["cap300_weights"],em["prior1_weights"])
            total_fits += base["em_last_change"].size
            unconverged["V2_3"] += int((base["em_last_change"]>cut).sum())
            for field in em.files:
                if field.endswith("_residual"):
                    key = field.removesuffix("_residual")
                    unconverged[key] = unconverged.get(key,0) + int((em[field]>cut).sum())
            if "random_roots" in oracle.files:
                new = set(oracle["random_roots"].ravel())
                old = set(base["history_stream_roots"].ravel()) | set(base["future_stream_roots"].ravel())
                ident = metadata(path)
                key = (ident["mechanism"],ident["dimension"],ident["data_seed"])
                for i in range(OLD_CONFIG["contexts"]):
                    old.add(str(role_seed(key,"normalization",i)))
                    for size in OLD_CONFIG["reference"]["draws_per_stream"]:
                        for rep in range(2):
                            old.add(str(role_seed(key,"distance_reference",size,rep,i)))
                assert len(new)==oracle["random_roots"].size and not new.intersection(old | ref_roots)
                ref_roots.update(new)
        oracle_info = json.loads(destination("oracle",path).with_suffix(".json").read_text())
        references_failed += not oracle_info["attempts"][-1]["passed"]
        with np.load(destination("budget",path)) as budget:
            for label in ("B","C"):
                data = budget[f"hard_{label}"]
                assert data.shape == (len(ALLOCATIONS),b,28) and np.isfinite(data).all()
    for file in (OUT/"budget/timings").glob("*.json"):
        records = json.loads(file.read_text())
        for record in records:
            assert len(record["formal_seconds"]) >= 10 and len(record["warmup_seconds"]) == PLAN["budget"]["warmups"]
            assert record["distance_operations"] == sum(int(np.prod(x)) for x in record["call_shapes"])
            timing_count += 1
    match = pd.read_json(OUT/"budget/allocation.json")
    assert len(match)==len(OLD_CONFIG["dimensions"])*len(ALLOCATIONS)
    hash_files = [CFG_PATH, *sorted(Path(__file__).parent.glob("*.py"))]
    json_write(OUT/"manifest.json", dict(
        baseline_commit=BASE, seed_count=OLD_CONFIG["last_seed"]-OLD_CONFIG["first_seed"]+1,
        panels_per_stage=len(expected), formal_cells_per_stage=len(expected)*len(ALLOCATIONS),
        em_fits_per_setting=total_fits, em_unconverged=unconverged, independent_reference_roots=len(ref_roots),
        reference_terminal_gate_failures=references_failed, timing_configurations=len(match),
        timed_method_and_candidate_cases=timing_count, matched_all_methods=int(match.match_all_C.sum()),
        saved_execution_failures={stage:len(list((OUT/stage/"failures").glob("*.json"))) for stage in stages},
        versions=dict(python=platform.python_version(),numpy=np.__version__,torch=torch.__version__),
        code_and_config_sha256={p.name:sha256(p) for p in hash_files}))
    print(f"Verified {len(expected)} panels per stage, {len(ref_roots)} isolated reference roots, {timing_count} timed cases.")


if __name__ == "__main__":
    verify()
