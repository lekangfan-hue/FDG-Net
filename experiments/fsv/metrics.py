import numpy as np
from scipy.stats import rankdata
from .base import *


def correction(truth,teacher,pred):
    use=(truth!=0)&(teacher!=0)&(pred!=0)
    bad=(truth!=teacher)&use
    ok=(truth==teacher)&use
    fixed=bad&(pred==truth)
    hurt=ok&(pred!=truth)
    def ratio(a,b):
        return a/b if b else np.nan
    n=use.sum()
    direct=ratio(((pred==truth)&use).sum()-ok.sum(),n)
    if n:
        assert np.isclose(direct,(fixed.sum()-hurt.sum())/n)
    return dict(n=n,excluded=use.size-n,errors=bad.sum(),fixed=fixed.sum(),damaged=hurt.sum(),
                rer=ratio(bad.sum(),n),ncr=ratio(fixed.sum(),bad.sum()),ndr=ratio(hurt.sum(),ok.sum()),net=direct)


def ranking(z):
    z=z.astype(float)
    d=np.linalg.norm(z[:,I0]-z[:,I1],axis=-1)
    return d,np.sign(d[:,K]-d[:,J])


def spread(z,d):
    sv=np.linalg.svd(z.astype(float)-z.astype(float).mean(1,keepdims=True),compute_uv=False)
    p=sv/np.maximum(sv.sum(1,keepdims=True),1e-30)
    return np.exp(-(p*np.log(p.clip(1e-30))).sum(1)),np.var(d,axis=1)


def auc(y,r):
    y=np.asarray(y,bool)
    pos=y.sum(-1)
    neg=y.shape[-1]-pos
    ranks=rankdata(r,axis=-1)
    return np.divide((ranks*y).sum(-1)-pos*(pos+1)/2,pos*neg,
                     out=np.full(pos.shape,np.nan),where=(pos*neg)>0)


def risk(y,r):
    y=np.asarray(y,int).ravel()
    r=r.ravel()
    order=np.argsort(r,kind="stable")
    n=np.arange(1,len(y)+1)
    def cum(ix):
        idx=np.flatnonzero(np.r_[True,np.diff(r[ix])!=0])
        size=np.diff(np.r_[idx,len(y)])
        return np.cumsum(np.repeat(np.add.reduceat(y[ix],idx)/size,size)),idx,size
    err,_,_=cum(order)
    rc=err/n
    tp,start,count=cum(order[::-1])
    ends=start+count-1
    ap=np.sum(np.diff(np.r_[0,tp[ends]])*tp[ends]/n[ends])/y.sum() if y.sum() else np.nan
    return dict(auroc=float(auc(y,r)),auprc=ap,aurc=rc.mean(),rer=y.mean()),rc


def scores(d,seed):
    return [np.random.default_rng(seed).random(d["y"].shape),-np.abs(d["mean"]),d["naive"],
            d["variance"],-d["z"],-d["boot"],-d["rel"],-d["w"]]
