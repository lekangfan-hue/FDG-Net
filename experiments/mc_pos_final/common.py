"""Shared experiment I/O and immutable run provenance."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.mc_pos.mc_sampling import draw, pooled_matrix, split_anchors
from fdgnet.mc_pos.trainer import prepare_fit


ROOT = PROJECT_ROOT
OUTPUT = ROOT / "outputs/mc_pos_final"
REPORT = ROOT / "reports/mc_pos_final"
CONFIG = ROOT / "configs/mc_pos_final"
BASELINE = "54418a92be7acdaf9d392f7731b0d00cc8cbce38"


def read_config(name):
    return yaml.safe_load((CONFIG / f"{name}.yaml").read_text())


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def check_history():
    tracked = git("diff", "--name-only", BASELINE).splitlines()
    allowed = ("fdgnet/mc_pos/", "configs/mc_pos_final/", "experiments/mc_pos_final/",
               "outputs/mc_pos_final/", "reports/mc_pos_final/", "tests/mc_pos/")
    changed = [p for p in tracked if not p.startswith(allowed)]
    if changed or git("branch", "--show-current") != "paper-mc-pos":
        raise RuntimeError(f"Historical files or active branch changed: {changed}")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def write_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    pd.DataFrame(frame).to_csv(temp, index=False)
    temp.replace(path)


def write_npz(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **data)
    temp.replace(path)


def fingerprint(cfg):
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode())
    for path in sorted((ROOT / "fdgnet/mc_pos").glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:20]


def effective(args):
    cfg = read_config("method")
    output = OUTPUT
    if args.smoke:
        output = OUTPUT / "smoke"
        cfg["mechanisms"] = ["gaussian_var"]
        cfg["dataset"].update(train_groups=2, validation_groups=1, test_groups=1,
                              anchors_per_group=5, descriptor_draws=8, validation_draws=24)
        cfg["training"].update(epochs=1, groups_per_batch=2, triplets_per_batch=12)
        cfg["reference"].update(draws=40, min_rho=-1.0, max_relative_error=10.0)
        cfg["ordinal"].update(tau_grid=[0.6, 1.2], pilot_seeds=[11999])
    return cfg, output, torch.device(args.device)


def add_arguments(parser):
    parser.add_argument("--device", default="cuda:1" if torch.cuda.device_count() > 1 else ("cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--smoke", action="store_true")


def metadata(cfg, device, started, elapsed, **extra):
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "source_fingerprint": fingerprint(cfg),
        "config": cfg, "start_utc": started, "end_utc": timestamp(), "duration_seconds": elapsed,
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__,
                        "platform": platform.platform(), "device": str(device),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                        "cuda_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
                        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        **extra,
    }


def make_fit(mechanism, seed, cfg, device, *, test):
    oracle, arrays, scales = split_anchors(mechanism, seed, cfg, include_test=test)
    val = arrays["validation"]
    count = cfg["dataset"]["validation_draws"]
    val_cloud = draw(oracle, val, count, mechanism, seed, "validation_pool")
    val_distance = pooled_matrix(val_cloud, val["group_id"], scales, count, device, within=True)
    fit_data, std = prepare_fit(oracle, arrays["train"], val, val_distance, scales, device, (mechanism, seed),
                                cfg["dataset"]["descriptor_draws"])
    return oracle, arrays, scales, fit_data, std


def select_on_validation(candidates: pd.DataFrame, key: str):
    if set(candidates) != {"mechanism", "data_seed", key, "validation_spearman"}:
        raise ValueError("Selection accepts only identifiers and validation Spearman")
    means = candidates.groupby(key).validation_spearman.mean().sort_index()
    return float(means.idxmax())
