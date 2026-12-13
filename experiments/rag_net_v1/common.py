from hashlib import sha256
from pathlib import Path
import yaml
from experiments.v2_3_2_theory_validation.common import ROOT, OLD, ALLOC, NAMES, git, utc, write_json, write_csv

CONFIG = ROOT/"configs/RAG-Net"
OUT = ROOT/"outputs/RAG-Net/V1.0"
REPORT = ROOT/"reports/RAG-Net/V1.0"
REL = OUT/"reliability"
SPEC = CONFIG/"reliability.yaml"
CFG = yaml.safe_load(SPEC.read_text())
SMOKE = yaml.safe_load((CONFIG/"smoke.yaml").read_text())
SOURCE = ROOT/CFG["source"]
if not SOURCE.is_dir():
    SOURCE = ROOT/"outputs/trusted_r1"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def signature():
    paths = [SPEC, *sorted((ROOT/"fdgnet/rag_net").glob("*.py")),
             *sorted((ROOT/"experiments/rag_net_v1").glob("*.py"))]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}
