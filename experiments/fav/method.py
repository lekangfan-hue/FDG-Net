"""Frozen FDG-Net. Only the batch planner and label-aware controls C,D use groups."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as fn
from experiments.fsv.train import H, F, RAGNet, predicted_gaps, Q, plan
from experiments.matc.train import StatNet

ARMS=list("ABCDEFGHIJK")+['L1','L2','L3','L4']
SCALES=['S0','I0','S2','S3','I2']
FACTORS={'S0':[1]*5,'I0':[2]*5,'S2':[1,.5,2,2,1],'S3':[1,2,.5,.5,1]}
PROJECTION=np.random.default_rng(127011).normal(size=(32,11))/np.sqrt(32)

def factors(name):
    if name=='I2':
        return np.exp(np.random.default_rng(127012).uniform(-np.log(4),np.log(4),120))
    return np.repeat(FACTORS[name],24)

def schedule(seed,n):
    assert n in [4,5]
    rng=np.random.default_rng(seed)
    return np.stack([np.concatenate([rng.permutation(24).reshape(8,3)+24*j for j in range(n)],1)
                     for _ in range(20)]).reshape(160,n*3)

def statistics(raw):
    x=raw.astype(float)
    avg=lambda a:a.mean((-2,-1))
    values=[avg(t*t) for t in [x[...,:1,:],x[...,-1:,:],x[...,1:-1,:],x[...,:-1,:],x[...,1:,:]]]
    for lag in (1,2):
        a,b=x[...,:-lag,:],x[...,lag:,:]
        l,r=a-a.mean(-2,keepdims=True),b-b.mean(-2,keepdims=True)
        cov=avg(l*r)
        values.extend([avg(a*b),cov,cov/np.maximum(np.sqrt(avg(l*l)*avg(r*r)),1e-12)])
    return np.stack(values,-1)

def channels(raw,x,n):
    """Rows before n are all training rows. No mechanism-specific standardization."""
    psi=statistics(raw)
    loc=psi[:n].reshape(-1,11)
    mu,sd=loc.mean(0),loc.std(0).clip(1e-8)
    placebo=x.reshape(*x.shape[:-2],32).astype(float)@PROJECTION
    return (psi-mu)/sd,placebo,mu,sd

def terms(pairs,var,valid,normalized=True):
    """Train-only constants. Invalid triplets cannot contribute to the loss."""
    assert pairs.ndim==var.ndim==2 and len(pairs)==len(var) and valid.shape==var.shape
    assert np.isfinite(pairs).all() and np.isfinite(var).all() and var.min()>=0
    scale=np.mean(pairs.astype(float)**2,1) if normalized else np.ones(len(pairs))
    good=scale>0
    v=np.zeros_like(var,dtype=float)
    v[good]=var[good]/scale[good,None]
    eligible=good[:,None]&valid
    c=np.median(v[eligible]) if eligible.any() else 0.
    u=np.ones_like(v)
    if c>0:
        u[good]=c/(c+v[good])
    u*=valid
    mass=u.sum(1)/valid.sum(1).clip(1)
    return scale,v,c,u,mass

def coefficients(method,pairs,var,y,order,*,group=None,extra=None):
    """Return exact batch coefficients, equivalent to the nested panel means."""
    valid=y!=0
    count=valid.sum(1)
    t=terms(pairs,var,valid,method in ('F','G','I','J','K'))
    _,_,_,u,mass=t
    if method in ('A','H'):
        mass=(count>0).astype(float)
    if method in ('C','D'):
        assert group is not None and len(group)==len(y)
        # Fixed training or current batch mean for each mechanism.
        for g in np.unique(group):
            idx=group==g
            if method=='C':
                mass[idx]=u[idx].sum()/max(count[idx].sum(),1)
        if method=='D':
            groupix=group[order]
            masses=np.zeros_like(order,dtype=float)
            for g in np.unique(group):
                member=groupix==g
                val=(u.sum(1)[order]*member).sum(1)/(count[order]*member).sum(1).clip(1)
                masses+=val[:,None]*member
    if method in ('B','F','L1','L3','L4'):
        if method in ('L1','L3','L4'):
            u=valid*(1. if method=='L1' else extra)
        w=u[order]
    elif method=='L2':
        return None
    else:
        assert method in 'ACDEGHIJK'
        if method!='D':
            masses=mass[order]
        w=(valid/count.clip(1)[:,None])[order]*masses[...,None]
    denom=w.sum((1,2),keepdims=True)
    assert (denom>0).all() and np.isfinite(w).all()
    return w/denom

def inputs(arm,cache,order,scale='S0'):
    n=int(order.max())+1
    y=cache['y'][:n].copy()
    p=cache['pairs'][:n]
    v=cache['variance'][:n]
    if scale!='S0':
        mult=factors(scale)[:,None]
        p,v=p*mult,v*mult**2
    if arm=='L1':
        y=np.sign(cache['votes'][:n])
    if arm=='L2':
        return y,p
    extra=cache[{'L3':'rel','L4':'boot'}[arm]][:n] if arm in ('L3','L4') else None
    group=np.arange(n)//24 if arm in ('C','D') else None
    return y,coefficients(arm,p,v,y,order,group=group,extra=extra)

def kind(arm):
    return 'stat' if arm=='K' else ('fused' if arm in 'HIJ' else 'raw')

class FDGNet(nn.Module):
    def __init__(self,branch):
        super().__init__()
        self.branch=branch
        if branch=='stat':
            self.stat=StatNet(11)
            return
        self.raw=RAGNet(4,8,4,H['embedding_dim'],H['encoder'])
        if branch=='fused':
            self.stat=nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,16))
            self.merge=nn.Linear(48,32)

    def forward(self,x,c,h):
        if self.branch=='stat':
            return self.stat(h,c)
        z=self.raw(x,c)
        if self.branch=='raw':
            return z
        return fn.normalize(self.merge(torch.cat((z,self.stat(h)),dim=-1)),dim=-1,eps=1e-8)

def initialize(branch,model,dev):
    torch.manual_seed(model)
    return FDGNet(branch).to(dev)

def encode(net,x,c,h):
    return net(x.flatten(0,1),c.flatten(0,1),h.flatten(0,1)).reshape(*x.shape[:2],32)

def loss(z,q,y,w):
    return (fn.softplus(-y*predicted_gaps(z,q)/H['temperature'])*w).sum()
