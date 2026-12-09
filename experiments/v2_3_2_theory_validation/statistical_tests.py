"""Seed-level intervals, paired budget effects and exact sign-flip inference."""
import numpy as np
import pandas as pd

from experiments.v2_3_1_robustness.exact import exact_sign_flip
from fdgnet.ucogl.statistics import holm_adjust
from .common import ALLOC, PLAN


def interval(values,test=False):
    vals=np.asarray(values,dtype=float)
    vals=vals[np.isfinite(vals)]
    n=len(vals)
    if not n:
        return dict(mean=np.nan,low=np.nan,high=np.nan,n_seeds=0)
    rng=np.random.default_rng(PLAN["bootstrap_seed"])
    choice=rng.integers(n,size=(PLAN["bootstrap_replicates"],n))
    low,high=np.quantile(vals[choice].mean(axis=1),[.025,.975])
    ret=dict(mean=float(vals.mean()),low=float(low),high=float(high),n_seeds=n)
    if test:
        sd=vals.std(ddof=1) if n>1 else 0.
        ret.update(dz=vals.mean()/sd if sd>0 else np.nan,p_exact=exact_sign_flip(vals))
    return ret


def adjust(out,keys):
    out["p_holm"]=np.nan
    for _,positions in out.dropna(subset=["p_exact"]).groupby(keys).groups.items():
        out.loc[positions,"p_holm"]=holm_adjust(out.loc[positions,"p_exact"])
    return out


def summaries(frame,keys,metrics):
    rows=[]
    for tags,g in frame.groupby(keys[0] if len(keys)==1 else keys,sort=True,dropna=False):
        tags=tags if isinstance(tags,tuple) else (tags,)
        by_seed=g.groupby("data_seed")[metrics].mean()
        for metric in metrics:
            rows.append(dict(zip(keys,tags),metric=metric,**interval(by_seed[metric])))
    return pd.DataFrame(rows)


def scope_frames(frame, strata):
    for keys in strata:
        if not keys:
            yield "macro",{},frame
            continue
        for tags,part in frame.groupby(keys[0] if len(keys)==1 else keys,dropna=False):
            tags=tags if isinstance(tags,tuple) else (tags,)
            yield " × ".join(keys),dict(zip(keys,tags)),part


def factorial(frame,metrics,strata):
    x,z=np.log2(np.asarray(ALLOC).T)-np.array([[5.5],[5.]])
    design=np.stack([np.ones_like(x),x,z,x*z],axis=-1)
    fit=np.linalg.pinv(design)
    cols=pd.MultiIndex.from_tuples(ALLOC,names=["M","R"])
    rows=[]
    for scope,desc,part in scope_frames(frame,strata):
        for metric in metrics:
            values=part.groupby(["data_seed","M","R"])[metric].mean().unstack(["M","R"]).reindex(columns=cols).dropna()
            coefficients=values.to_numpy() @ fit.T
            for idx,effect in enumerate(("M","R","M×R"),1):
                rows.append(dict(**desc,scope=scope,metric=metric,effect=effect,**interval(coefficients[:,idx],test=True)))
    return adjust(pd.DataFrame(rows),["scope","effect"])


def axes(frame,metrics,strata):
    rows=[]
    for scope,desc,part in scope_frames(frame,strata):
        for axis,anchor,lo,hi in (("M","R",16,128),("R","M",8,128)):
            for metric in metrics:
                v=part.loc[part[anchor]==128].groupby(["data_seed",axis])[metric].mean().unstack(axis)
                rows.append(dict(**desc,scope=scope,metric=metric,axis=axis,low_budget=v[lo].mean(),high_budget=v[hi].mean(),
                                 **interval((v[hi]-v[lo]).dropna(),test=True)))
    return adjust(pd.DataFrame(rows),["scope","axis"])
