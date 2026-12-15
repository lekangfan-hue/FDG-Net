from hashlib import sha256
import numpy as np
import pandas as pd
import pytest
import torch

from experiments.rag_net_v1.build_supervision import make_panel, normalize
from experiments.rag_net_v1.evaluate import make_targets,metrics
from experiments.rag_net_hierarchical_attribution.design import PLAN, SEEDS, training_data, schedule, assign
from experiments.rag_net_hierarchical_attribution.run import train_once
from experiments.rag_net_hierarchical_attribution.verify_run import recover,verify_runs,validate_reference
from experiments.rag_net_hierarchical_attribution.inference import PRIMARY, comparisons, exact_sign_flip
from experiments.rag_net_hierarchical_attribution.crosscheck import exact_probability
from experiments.v2_3_finite_sample_geometry.estimation import pair_to_triplets
from fdgnet.rag_net.training import embeddings
from fdgnet.rag_net.variance_attribution import components, statistics, weights
from fdgnet.rag_net.hierarchical_attribution import (
    METHODS,LEVELS,batch_stats,hierarchical_shuffle,validate,decompose)

Q = pair_to_triplets(np.triu_indices(8,1),8)[0]
G = np.random.default_rng(43).normal(size=(24,5,168))
P = components(G)
CV = np.median(P["mean_variance"])
Y, W, _ = weights(P,Q[0],CV,126103,("gaussian",4,130000))
M = np.repeat(np.arange(2),2)
IDS = (M[:,None], np.tile([1,2],2)[:,None], np.repeat([0,1],4))
A = np.arange(1,33).reshape(4,8)/40
A[0,:5] = 0
V = A>0


def shuffle(level,rep=1401):
    return hierarchical_shuffle(A,V,*IDS,level,(126203,rep))


def test_original_and_directions():
    labels = Y[None,None].copy()
    labels[0,0,0] = 0
    before = labels.copy()
    out = assign(dict(labels=labels,cv=CV,mean_variance=P["mean_variance"][None],
                      mechanism=np.array(["a"]),panel=np.array([42]),anchor=Q[0]),1400)
    np.testing.assert_array_equal(out["U-Variance"][0,0,1:],W["U-Variance"][1:])
    np.testing.assert_array_equal(labels,before)
    for method in METHODS:
        np.testing.assert_array_equal(labels*np.sign(out[method]),before)
        assert out[method][0,0,0]==0


@pytest.mark.parametrize("level",LEVELS)
def test_group_boundaries(level):
    w,idx,_ = shuffle(level)
    validate(A,w,idx,V,IDS,level)
    for ids in IDS[:3-LEVELS.index(level)]:
        full = np.broadcast_to(ids,A.shape)
        np.testing.assert_array_equal(full,full.ravel()[idx])
    np.testing.assert_array_equal(np.sort(A[V]),np.sort(w[V]))
    np.testing.assert_array_equal(idx[~V],np.flatnonzero(~V))
    assert statistics(A.ravel())==statistics(w.ravel())


@pytest.mark.parametrize("level",LEVELS)
def test_determinism(level):
    w,index,roots = shuffle(level)
    assert roots==shuffle(level)[2]
    np.testing.assert_array_equal(index,shuffle(level)[1])
    assert set(roots).isdisjoint(shuffle(level,1402)[2])
    assert not np.array_equal(w,shuffle(level,1402)[0])


def test_reject_replication_axis():
    with pytest.raises(ValueError):
        hierarchical_shuffle(A[None],V[None],*IDS,"global",(2,3))


def test_reject_invalid():
    with pytest.raises(ValueError):
        hierarchical_shuffle(A+0.1,V,*IDS,"panel",(2,3))


def test_decomposition_unbalanced():
    sums,means = decompose(A,V,IDS)
    x = A[V]
    expect = 0.
    for i in range(2):
        a = A[M==i][V[M==i]]
        expect += len(a)*(a.mean()-x.mean())**2
    assert np.isclose(sums["mechanism"],expect)
    assert means[(0,1)][0]==3
    assert np.isclose(sum(sums[k] for k in ("mechanism","panel","anchor","triplet")),x.var()*len(x))


@pytest.mark.parametrize("level",LEVELS)
def test_batch_stats(level):
    order = np.array([[0,2],[1,3]])
    w = shuffle(level)[0]
    stats,shares,rho = batch_stats(w,order,M)
    for n,row in enumerate(order):
        raw = w[row].astype("f").astype(float)
        assert np.isclose(stats["total"][n],raw.sum())
        assert np.isclose(stats["ess"][n],raw.sum()**2/(raw**2).sum())
        np.testing.assert_allclose(shares[n],raw.sum(1)/raw.sum())
        np.testing.assert_allclose(rho[n],shares[n])
    if level in ("anchor","panel"):
        np.testing.assert_array_equal(np.sort(A),np.sort(w))
        np.testing.assert_allclose(shares,batch_stats(A,order,M)[1])


def test_no_test_leakage():
    with pytest.raises(ValueError):
        training_data([make_panel("gaussian",140060)],"cpu",1400)
    x = np.arange(10)
    y = normalize(x,x,dict(x_mean=2,x_std=2,c_mean=1,c_std=2))
    np.testing.assert_array_equal(y[0],(x-2)/2)


def test_additive():
    frame = pd.DataFrame([dict(data_replication=s,method=m,
        **{PRIMARY:((s*(j+1))%211)/13440}) for s in SEEDS for j,m in enumerate(METHODS)])
    effects,_ = comparisons(frame)
    assert np.isclose(effects["mean"].iloc[0],effects["mean"].iloc[1:].sum())
    assert (effects["mean"]<0).any()


def test_sign_flip():
    d = np.arange(-10,20)
    assert exact_probability(d)==exact_sign_flip(d)

def frame():
    return pd.DataFrame([dict(data_seed=1400,method=m,model_seed=s,parameters=72736,updates=160,
                          skipped=0,split_hash="x",label_sha="y",train_sha="z",initialization=s,
                          schedule=sha256(schedule(s).tobytes()).hexdigest(),train_panels=120) for m in METHODS for s in PLAN["model_seeds"]])


def test_equal_budgets_and_labels():
    verify_runs(frame(),{"train_panels":120})
    for k in ("updates","train_panels","label_sha","split_hash","train_sha"):
        data = frame()
        data.loc[0,k] = -1 if k in ("updates","train_panels") else "changed"
        with pytest.raises(AssertionError):
            verify_runs(data,{"train_panels":120})


def test_initialization_schedule():
    for k in ("initialization","schedule"):
        data = frame()
        data.loc[0,k] = -1 if k=="initialization" else "different"
        with pytest.raises(AssertionError):
            verify_runs(data,{})


def small_fit():
    rng = np.random.default_rng(53)
    x,c = [torch.tensor(rng.normal(size=shape),dtype=torch.float32)
           for shape in ((1,8,8,4),(1,8,4))]
    labels,w = [torch.tensor(v[None,None],dtype=torch.float32) for v in (Y,W["U-Variance"])]
    return x,c,train_once(x,c,torch.tensor(Q),labels,w,126001,dict(PLAN,epochs=1))


def test_replay():
    _,_,(_,a,b,g) = small_fit()
    _,_,(_,c,d,h) = small_fit()
    assert a==c and b==d
    np.testing.assert_array_equal(g,h)


def test_checkpoint(tmp_path):
    x,c,(net,meta,_,_) = small_fit()
    torch.save(net.state_dict(),tmp_path/"net.pt")
    with torch.no_grad():
        np.testing.assert_array_equal(recover(tmp_path/"net.pt",x,c,meta["final_state"]),
                                      embeddings(net,x,c).numpy())


def test_panel_reconstruction(tmp_path):
    bank = make_panel("gaussian",140060)
    target,_ = make_targets([bank],"cpu")
    validate_reference(target)
    z = np.random.default_rng(4).normal(size=(1,8,32))
    np.savez(tmp_path/"test.npz",z=z,**target)
    with np.load(tmp_path/"test.npz") as saved:
        rec = metrics(saved["z"],saved)[0]
    i,j,k = Q
    dist = np.linalg.norm(z[0,:,None]-z[0,None,:],axis=-1)
    assert np.isclose(rec[PLAN["primary_metric"]],((dist[i,k]-dist[i,j])*target["oracle_gap"][0]>0).mean())
    with pytest.raises(RuntimeError):
        validate_reference(dict(reference_passed=[False]))
