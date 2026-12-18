import numpy as np
import pandas as pd
import pytest
import torch
from experiments.fsv.base import *
from experiments.fsv.stats import estimate
from experiments.fsv.train import labels, rnc, factorial, plan
from experiments.fsv.metrics import ranking,correction
from fdgnet.rag_net.losses import ranking_loss
from experiments.rag_net_v1.build_supervision import split_signature

def test_no_pseudo_replication():
    with pytest.raises(AssertionError):
        estimate(pd.Series(np.ones(60),index=list(SEEDS)*2))

def test_leak_guard():
    ps=banks(P["pilot"])
    with pytest.raises(ValueError):
        split_signature(ps[:120],ps[119:])
    assert len({v.key for v in ps})==145

def test_mass():
    w=torch.rand(15,1,168,dtype=torch.float64)
    y=torch.ones_like(w)
    g=torch.randn(15,168,dtype=w.dtype)
    direct=ranking_loss(g,y,w,.15)
    matrix=w.reshape(5,-1)
    group=matrix.sum(-1)
    conditional=matrix/group[:,None]
    reconstructed=(conditional*(group/group.sum())[:,None]).reshape_as(w)
    torch.testing.assert_close(direct,ranking_loss(g,y,reconstructed,.15))
    torch.testing.assert_close(direct,ranking_loss(g,y,factorial(w,'D'),.15))

def test_ranking_is_shared():
    z=np.random.default_rng(1).normal(size=(8,8,32))
    d,y=ranking(z)
    i,j,k=Q
    np.testing.assert_array_equal(y,np.sign(np.linalg.norm(z[:,i]-z[:,k],axis=-1)-
                                           np.linalg.norm(z[:,i]-z[:,j],axis=-1)))

def test_rnc_reference():
    torch.manual_seed(23)
    z=torch.randn(2,8,32,dtype=torch.double)
    raw=torch.randn(2,28,dtype=torch.double)
    target=torch.empty(2,8,8,dtype=torch.double)
    target[:,I0,I1]=target[:,I1,I0]=raw
    logits=-torch.cdist(z,z)/.15
    values=[]
    for batch in range(2):
        for i in range(8):
            for j in range(8):
                if j!=i:
                    allowed=[k for k in range(8) if k!=i and target[batch,i,k]>=target[batch,i,j]]
                    values.append(torch.logsumexp(logits[batch,i,allowed],0)-logits[batch,i,j])
    torch.testing.assert_close(rnc(z,raw),torch.stack(values).mean())

def test_exposure():
    assert np.bincount(plan(126001,96,"M8").ravel()).tolist()==[20]*96
    assert np.bincount(plan(126001,120,"M8").ravel()).tolist()==[16]*120

def test_correct_mixed():
    y=np.array([1,-1,0,-1,1])
    t=np.array([1,1,1,-1,0])
    pred=np.array([1,-1,1,0,1])
    c=correction(y,t,pred)
    assert c["excluded"]==3 and c["net"]==.5

def test_exact_boundary_half_credit():
    from experiments.rag_net_variance_attribution.crosscheck import exact_probability
    k=np.arange(-14,16)
    x=(.69+k/13440)-.69
    assert estimate(pd.Series(x,index=SEEDS))["p"]==exact_probability(k)
