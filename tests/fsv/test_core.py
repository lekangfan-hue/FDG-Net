import pytest
import numpy as np
import torch
from sklearn.metrics import roc_auc_score,average_precision_score
from experiments.fsv.train import *
from experiments.fsv.teacher import summaries
from experiments.fsv.metrics import *
from fdgnet.rag_net.estimators import from_terms
from fdgnet.rag_net.variance_attribution import weights,components
from fdgnet.rag_net.hierarchical_attribution import hierarchical_shuffle,validate

def test_energy_mmd():
    x=np.array([1.,4.,0.,9.,11.,3.])
    d=np.abs(x[:,None]-x)
    kernel=(np.abs(x)[:,None]+np.abs(x)-d)/2
    def calc(k):
        a,b=k[:3,:3],k[3:,3:]
        return (a.sum()-a.trace()+b.sum()-b.trace())/6-2*k[:3,3:].mean()
    assert np.isclose(2*calc(kernel),-calc(d))

def test_shared():
    u=np.random.default_rng(1).normal(size=(24,5,28))
    d=summaries(u,u,2)
    x=u.mean(1)
    cov=np.cov(x.T)
    np.testing.assert_allclose(d["naive"]-d["variance"],2*cov[J,K]/24,atol=1e-15)
    np.testing.assert_array_equal(d["y"],np.sign((x[:,K]-x[:,J]).mean(0)))
    np.testing.assert_allclose(d["variance"],d["history"]+d["future"])

def test_noise():
    a,b,c=map(np.array,[[1]*5,[1,1,-1,-1,-1],[-1,1,1,-1,1]])
    v=correction(a,b,c)
    assert np.isclose(v["net"],v["rer"]*v["ncr"]-(1-v["rer"])*v["ndr"])

def test_arms():
    w=torch.rand(15,1,168)
    assert torch.equal(factorial(w,"D"),w)
    torch.testing.assert_close(factorial(w,"B").reshape(5,-1).sum(1),w.reshape(5,-1).sum(1))
    totals=factorial(w,"C").reshape(5,-1).sum(1)
    torch.testing.assert_close(totals,totals[0].expand(5))
    assert (balance(2)==balance(2)).all()

def test_independence():
    assert len(set(sum([list(range(*x)) for x in [(0,120),(120,125),(125,145)]],[])))==145
    x=dict(y=np.ones((2,168)),w=np.ones((2,168)))
    assert np.array_equal(labels(x,"M8")[0],labels(x,"M8",-x["y"])[0])
    assert set(P["models"])==set(H["model_seeds"])
    assert H["updates"]==160 and len(SEEDS)==30

def test_spread():
    z=np.ones((20,8,32))
    rank,var=spread(z,ranking(z)[0])
    assert (rank==1).all() and (var==0).all()

def test_risk():
    y=[1,0,1,0,0]
    r=np.array([4,2,3,3,1])
    a,_=risk(y,r)
    assert np.isclose(a['auprc'],average_precision_score(y,r))
    assert abs(a["auroc"]-roc_auc_score(y,r)) <= np.finfo(float).eps
    assert np.isnan(auc(np.ones(3),np.arange(3)))

def test_budget():
    for m in ["M2","M3","M6","M8","A","D"]:
        order=plan(126001,120,m)
        assert len(order)==160
        assert len(np.unique(np.bincount(order.ravel())))==1
