"""Shared constants and checkpoint-safe IO."""
import os,json,time,hashlib,resource
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import torch,yaml
from experiments.rag_net_v1.common import ROOT,CFG,OLD,digest,write_json,write_csv,git
from experiments.rag_net_v1.build_supervision import raw_features,normalize,make_panel,split_signature
from experiments.rag_net_hierarchical_attribution.design import PLAN as H
from fdgnet.mc_pos.mc_sampling import stream_seed
from experiments.v2_3_finite_sample_geometry.estimation import pair_to_triplets,margins
P=yaml.safe_load(Path(__file__).with_name("plan.yaml").read_text())
DEST=ROOT/"results/fsv"
AGG=DEST/"aggregated"
ST=DEST/"statistics"
FIG=ROOT/"figures/fsv"
REPORT=ROOT/"reports/fsv"
F=H["mechanisms"]
SEEDS=range(P["seeds"][0],P["seeds"][1]+1)
Q,J,K=pair_to_triplets(np.triu_indices(8,1),8)
I0,I1=np.triu_indices(8,1)
B,C=H["B"],H["C"]
SL=dict(train=slice(0,120),val=slice(120,125),test=slice(125,145))
MECH=np.repeat(F,24).tolist()+F+np.repeat(F,4).tolist()
def path(s):
    return DEST/"raw"/str(s)
def save(p,**data):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(str(p)+".tmp","wb") as file:
        np.savez(file,**data)
    os.replace(str(p)+".tmp",p)
def read(p):
    with np.load(p) as f:
        return dict(f)
def pack(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def device():
    assert __debug__
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(1)
    assert "4090" in torch.cuda.get_device_name()
    return torch.device("cuda")
def banks(s):
    assert s in SEEDS or s==P["pilot"]
    panels=[make_panel(f,s*100+i) for offsets in (range(24),[40],range(60,64))
            for f in F for i in offsets]
    split_signature(panels[:120],panels[120:])
    split_signature(panels[120:125],panels[125:])
    return panels
def score_sign(y,z):
    return (1+y*z)/2
def verify(p):
    x=json.loads(p.read_text())
    for k,v in x["files"].items():
        assert digest(p.parent/k)==v,(p,k)
    return x
def seal(p,files,**meta):
    write_json(p,dict(**meta,files={str(file.relative_to(p.parent)):digest(file) for file in files}))
