"""Audit exact panel identities, indexed geometry and all archived axes."""
import json

import numpy as np

from experiments.v2_3_finite_sample_geometry.estimation import pair_to_triplets
from .common import ALLOC, ARCHIVE, KEY, NAMES, OLD, OUT, PLAN, ROBUSTNESS, done, old_panel, write_json


def verify_shape(archive, field, shape):
    x=archive[field]
    if x.shape!=shape or not np.isfinite(x).all():
        raise ValueError(f"{field}: found {x.shape}; required {shape} and finite values")
    return x


def validate_panel(name,ident):
    b,c,n,p,t=(PLAN[k] for k in ("history_repeats","future_clouds","contexts","pairs","triplets"))
    d,m=ident["dimension"],len(PLAN["M"])
    pairs=np.triu_indices(n,1)
    triples,left,right=pair_to_triplets(pairs,n)
    with np.load(old_panel(name)) as base:
        verify_shape(base,"distance",(len(ALLOC),b,c,p))
        checks={"allocation":ALLOC,"M_levels":PLAN["M"],"pair_i":pairs[0],"pair_j":pairs[1],
                "triplet_left":left,"triplet_right":right,"triplets":triples}
        for k,expected in checks.items():
            if not np.array_equal(base[k],expected):
                raise ValueError(f"Archived {k} differs from the fixed design")
        for k,shape in (("fitted_weights",(m,n,b,3)),("oracle_weights",(n,3)),("reference_distance",(p,)),
                        ("reference_streams",(2,p)),("scales",(d,)),("histories",(n,OLD["anchor_history_length"],d))):
            verify_shape(base,k,shape)
        if base["conditions"].shape[0]!=n or not np.isfinite(base["conditions"]).all():
            raise ValueError("Invalid archived conditions")
        if not np.all(base["scales"]>0) or not all(np.allclose(base[k].sum(axis=-1),1) and (base[k]>=0).all()
                                                  for k in ("fitted_weights","oracle_weights")):
            raise ValueError("Invalid archived scales or mixture weights")
    for phase in ("base","em","oracle","budget"):
        folder=ARCHIVE if phase=="base" else ROBUSTNESS/phase/"panels"
        info=json.loads((folder/f"{name}.json").read_text())
        if any(info[k]!=ident[k] for k in KEY):
            raise ValueError(f"Incorrect metadata for {phase}")
    with np.load(ROBUSTNESS/"em/panels"/f"{name}.npz") as a:
        for v in ("cap300","cap500","prior0.1","prior1","prior10"):
            verify_shape(a,v+"_weights",(m,n,b,3))
            verify_shape(a,v+"_residual",(m,n,b))
    with np.load(ROBUSTNESS/"oracle/panels"/f"{name}.npz") as o:
        levels=o["levels"]
        if ident["mechanism"] in ("gaussian","gaussian_mixture"):
            verify_shape(o,"reference_squared",(len(levels),p))
        else:
            verify_shape(o,"block_squared",(2,int(levels[-1]//o["block_size"]),p))
    with np.load(ROBUSTNESS/"budget/panels"/f"{name}.npz") as a:
        for k in ("hard_B","hard_C"):
            verify_shape(a,k,(len(ALLOC),b,p))


def audit():
    archive_folders={"V2.3":ARCHIVE,**{s:ROBUSTNESS/s/"panels" for s in ("em","oracle","budget")}}
    counts={k:len(list(v.glob("*.npz"))) for k,v in archive_folders.items()}
    errors=[]
    for stage,folder in archive_folders.items():
        found={p.stem for p in folder.glob("*.npz")}
        if found!=NAMES.keys():
            errors.append(dict(stage=stage,missing=sorted(NAMES.keys()-found),extra=sorted(found-NAMES.keys())))
    for name,ident in NAMES.items():
        try:
            validate_panel(name,ident)
        except (OSError,KeyError,ValueError) as exc:
            errors.append(dict(panel=name,error=str(exc)))
    result=dict(completed=not errors,counts=counts,diagnostics=errors,base_commit=PLAN["base_commit"],
                v2_3_commit=PLAN["v2_3_commit"],mechanisms=PLAN["mechanisms"],dimensions=PLAN["dimensions"],
                seeds=list(range(PLAN["first_seed"],PLAN["last_seed"]+1)),allocations=ALLOC,
                distance_shape=[20,24,5,28],triplets=168)
    write_json(OUT/"data_audit.json",result)
    if errors:
        raise RuntimeError(f"Archive audit found {len(errors)} issues")
    done("audit",panels=len(NAMES))
    print(f"Audited {len(NAMES)} matched panels across the four archives.",flush=True)
