"""Frozen configuration and phase-owned outputs."""

import hashlib
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone

import numpy as np
import yaml

from fdgnet.utils.config import PROJECT_ROOT


ROOT = PROJECT_ROOT
OUT = ROOT / "outputs/V2.3"
REPORT = ROOT / "reports/V2.3"
BASE = "84bff203217982931cd9e6e6eb3a77bab989748f"
ALLOWED = ("experiments/v2_3_finite_sample_geometry/", "configs/V2.3/", "reports/V2.3/", "outputs/V2.3/")


def config(name):
    return yaml.safe_load((ROOT / "configs/V2.3" / f"{name}.yaml").read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def protect_history():
    changed = git("diff", "--name-only", BASE).splitlines()
    other = [item for item in changed if not item.startswith(ALLOWED)]
    if git("branch", "--show-current") != "v2.3-finite-sample-geometry" or other:
        raise RuntimeError(f"Incorrect branch or changes to historical files: {other}")


def utc():
    return datetime.now(timezone.utc).isoformat()


def json_write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_archive(path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending.npz")
    np.savez_compressed(temp, **payload)
    temp.replace(path)


def data_fingerprint():
    digest = hashlib.sha256()
    for name in ("factorial", "p0"):
        digest.update((ROOT / "configs/V2.3" / f"{name}.yaml").read_bytes())
    for name in ("design.py", "oracle.py", "estimation.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def grid(cfg):
    return [(m, r) for m in cfg["M"] for r in cfg["R"]]
