"""Locations and fixed baseline controls for V2.3.1."""

from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np
import yaml

from experiments.v2_3_finite_sample_geometry.design import ROOT, config, git, grid, json_write, save_archive, utc


OLD = ROOT / "outputs/V2.3"
OUT = ROOT / "outputs/V2.3.1"
REPORT = ROOT / "reports/V2.3.1"
BRANCH = "v2.3.1-robustness-lmr-design"
CFG_PATH = ROOT / "configs/V2.3.1/robustness.yaml"
OLD_CONFIG = config("factorial")
PLAN = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
BASE = PLAN["baseline_commit"]
BASE_PANELS = OLD / "factorial/panels"
SLOPE = json.loads((OLD / "p0/soft_bce_calibration.json").read_text())["slope"]
ALLOCATIONS = np.asarray(grid(OLD_CONFIG))
KEY = ["mechanism", "dimension", "data_seed"]
METHODS = ("Hard Ranking", "Fixed Smoothing", "MC-POS", "MC-POS + Soft-BCE")


def guard():
    allowed = ("configs/V2.3.1/", "configs/V2.4/", "reports/V2.3.1/", "reports/V2.4/",
               "outputs/V2.3.1/", "experiments/v2_3_1_robustness/", "experiments/v2_4_lmr_bridge/")
    changes = git("diff", "--name-only", BASE).splitlines()
    if git("branch", "--show-current") != BRANCH or any(not p.startswith(allowed) for p in changes):
        raise RuntimeError("V2.3.1 requires its independent branch and unchanged baseline files")
    if len(list(BASE_PANELS.glob("*.npz"))) != 400:
        raise RuntimeError("Incomplete frozen baseline")


def panels(worker=0, workers=1) -> Iterator[Path]:
    for idx, path in enumerate(sorted(BASE_PANELS.glob("*.npz"))):
        if idx % workers == worker:
            yield path


def metadata(path):
    info = json.loads(path.with_suffix(".json").read_text())
    return {name: info[name] for name in KEY}


def destination(stage, path):
    return OUT / stage / "panels" / path.name


def stage_run(stage, capture, worker, workers, device):
    import traceback

    guard()
    start = utc()
    done, failures = 0, []
    for path in panels(worker, workers):
        try:
            capture(path, device)
            done += 1
            print(f"{stage}/{worker} #{done} {path.stem}", flush=True)
        except Exception:
            failure = dict(panel=path.stem, time=utc(), traceback=traceback.format_exc())
            failures.append(failure)
            json_write(OUT / stage / "failures" / f"{path.stem}_{utc().replace(':', '')}.json", failure)
            print(failure["traceback"], flush=True)
    json_write(OUT / stage / f"worker_{worker}.json", dict(started_utc=start, ended_utc=utc(), done=done, failures=failures))
    if failures:
        raise RuntimeError(f"{stage} preserved {len(failures)} failed panels")


def run_entry(stage, capture):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("worker must be within the declared worker count")
    stage_run(stage, capture, args.worker, args.workers, args.device)
