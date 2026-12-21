import json, os, sys, hashlib, time, subprocess, re, traceback, resource, math, itertools
from pathlib import Path
import numpy as np
import pandas as pd
import torch,yaml
from experiments.fsv.base import save,read,verify,pack,digest,stream_seed,ROOT
from experiments.fav import method as fav
from experiments.fav.engine import Step,state_digest
from experiments.fsv.forecast_data import ridge,estimate,summaries
from experiments.fsv.forecast import score
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories
D=ROOT/'experiments/rev9'
O=ROOT/'results/rev9'
RAW=O/'raw'
RPT=ROOT/'reports/rev9'
FIG=ROOT/'figures/rev9'
OFF=RAW/'official'
CFG=ROOT/'configs/rev9.yaml'
PFILE=ROOT/'configs/protocol_P.yaml'
SPEC=ROOT/'FDG-Net_REV9_Codex.md'
C=yaml.safe_load(CFG.read_text())
NAMES=C['datasets']
SEEDS=C['seeds']
ARMS=C['arms']
OLD={'ECL':'electricity','Traffic':'traffic','Weather':'weather'}
FS=Path(os.environ.get('FSV_RAW',ROOT.parent/'FDG-Net-fsv/results/fsv/raw'))
STRONG='SSGE_S5'
def sha(x):
    return hashlib.sha256(x).hexdigest()
def atomic(path,writer):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    writer(tmp)
    os.replace(tmp,path)
def dump(path,obj):
    atomic(path,lambda p:p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n'))
def csv(path,frame):
    atomic(path,lambda p:pd.DataFrame(frame).to_csv(p,index=False,float_format='%.16g'))
def textfile(path,s):
    atomic(path,lambda p:p.write_text(s.strip()+'\n'))
def seal(path,files,**meta):
    dump(path,dict(**meta,files={str(f.relative_to(path.parent)):digest(f) for f in files}))
def git(*args,where=ROOT):
    return subprocess.check_output(['git',*args],cwd=where,text=True).strip()
def env():
    torch.set_num_threads(1)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    return torch.device('cuda')
def family(name):
    return 'ETT' if name.startswith('ETT') else 'PEMS' if name.startswith('PEMS') else name
def horizons(n):
    return [12,24,36,48] if family(n)=='PEMS' else [96,192,336,720]
def groupcols(width):
    return [np.arange(i,i+4)%width for i in range(0,width,4)]
def lock():
    return json.loads((O/'freeze.json').read_text())
def root():
    return O/lock()['hash']
def cache(n,tag='main'):
    return RAW/'prepared'/n/(tag+'.npz')
def jobkey(n,arm,seed,stage='main'):
    return f'{stage}/{n}/{arm}/{seed}'
def codehash():
    files=[CFG,PFILE,SPEC,RPT/"protocol.md",*sorted(p for p in D.glob('*.py') if p.name!='render.py')]
    return {str(p.relative_to(ROOT)):digest(p) for p in files}
