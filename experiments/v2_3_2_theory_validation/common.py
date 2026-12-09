"""Configuration, branch protection and phase records."""
import json
from itertools import product
from pathlib import Path
import subprocess
from datetime import datetime, timezone

import yaml

from fdgnet.utils.config import PROJECT_ROOT

ROOT = PROJECT_ROOT
CONFIG = ROOT/"configs/V2.3.2/theory_validation.yaml"
PLAN = yaml.safe_load(CONFIG.read_text())
OLD = yaml.safe_load((ROOT/"configs/V2.3/factorial.yaml").read_text())
OBJECTIVE = "v2.3.2-theory-validation"
ARCHIVE = ROOT/"outputs/V2.3/factorial/panels"
ROBUSTNESS = ROOT/"outputs/V2.3.1"
OUT = ROOT/"outputs/V2.3.2"
REPORT = ROOT/"reports/V2.3.2"
ALLOC = tuple(product(PLAN["M"],PLAN["R"]))
KEY = ["mechanism","dimension","data_seed"]
SEEDS = tuple(range(PLAN["first_seed"],PLAN["last_seed"]+1))
NAMES = {f"{m}_d{d}_s{s}":dict(zip(KEY,(m,d,s)))
         for m,d,s in product(PLAN["mechanisms"],PLAN["dimensions"],SEEDS)}


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def guard():
    allowed=("configs/V2.3.2/","outputs/V2.3.2/","reports/V2.3.2/","experiments/v2_3_2_theory_validation/")
    if git("branch","--show-current")!=OBJECTIVE:
        raise RuntimeError("Use the V2.3.2 theory branch")
    for name in git("diff","--name-only",PLAN["base_commit"]).splitlines():
        if not name.startswith(allowed):
            raise RuntimeError(f"Protected baseline file changed: {name}")
    for key in ("mechanisms","dimensions","first_seed","last_seed","contexts","M","R"):
        if PLAN[key]!=OLD[key]:
            raise RuntimeError(f"Design differs from archived configuration: {key}")
    if PLAN["history_repeats"]!=OLD["B"] or PLAN["future_clouds"]!=OLD["vote_clouds"]+1:
        raise RuntimeError("Repeat design differs from the archive")


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".pending")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    temp.replace(path)


def write_csv(path,frame):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".pending")
    frame.to_csv(temp,index=False)
    temp.replace(path)


def done(phase,**details):
    write_json(OUT/"phases"/f"{phase}.json",dict(phase=phase,completed=True,utc=utc(),**details))


def require(phase):
    p=OUT/"phases"/f"{phase}.json"
    if not p.is_file() or not json.loads(p.read_text())["completed"]:
        raise RuntimeError(f"Phase {phase} must be completed first")


def old_panel(name):
    return ARCHIVE/f"{name}.npz"


def replay_file(name):
    return OUT/"reconstruction"/f"{name}.npz"
