import numpy as np
import pandas as pd
import pytest
import torch

from experiments.rag_net_v1.build_supervision import make_panel, split_signature
from experiments.rag_net_v1.evaluate import make_targets,metrics
from experiments.rag_net_variance_attribution.design import PLAN,training_data,reference_roots
from experiments.rag_net_variance_attribution.run import train_once
from experiments.rag_net_variance_attribution.verify_run import recover,verify_runs,validate_reference
from experiments.v2_3_finite_sample_geometry.estimation import pair_to_triplets
from experiments.v2_3_finite_sample_geometry.oracle import role_seed
from fdgnet.rag_net.training import embeddings
from fdgnet.rag_net.variance_attribution import METHODS, PAIRS, components, statistics, verify_pair, weights


Q = pair_to_triplets(np.triu_indices(8,1),8)[0]
G = np.random.default_rng(43).normal(size=(24,5,168))
P = components(G)
CV = np.median(P["mean_variance"])
Y,W,ROOTS = weights(P,Q[0],CV,71,("gaussian",4,130000))


def test_variance_identity():
    np.testing.assert_allclose(P["h"]+P["f"],G.mean(1).var(0,ddof=1)/24)


def test_mean_variance_weight():
    np.testing.assert_array_equal(W["U-Variance"],CV/(CV+P["mean_variance"]))


def test_negative_history_retained():
    negative = P["history"]<0
    assert negative.any() and (W["U-History-Variance"][negative]==1).all()
    np.testing.assert_array_equal(W["U-History-Variance"],CV/(CV+np.maximum(0,P["history"])/24))


def test_future_nonnegative():
    assert P["future"].min()>=0
    np.testing.assert_array_equal(W["U-Future-Variance"],CV/(CV+P["future"]/120))


def test_label_shared_and_tie():
    parts = components(G.copy())
    parts["mean"][0] = 0
    y,w,_ = weights(parts,Q[0],CV,71,("gaussian",4,130000))
    np.testing.assert_array_equal(y[1:],np.sign(G.mean((0,1)))[1:])
    assert set(w)==set(METHODS) and all(v[0]==0 for v in w.values())


def test_strict_anchor_distributions():
    for a,b in PAIRS:
        for i in range(8):
            np.testing.assert_array_equal(np.sort(W[a][Q[0]==i]),np.sort(W[b][Q[0]==i]))
        with pytest.raises(AssertionError):
            verify_pair(W[a],np.roll(W[b],21),Q[0])


def test_ess_and_moments():
    for a,b in PAIRS:
        assert statistics(W[a])==statistics(W[b])


def test_effective_permutation():
    assert len(set(ROOTS))==3
    for a,b in PAIRS:
        assert (W[a]!=W[b]).any()
        with pytest.raises(ValueError):
            verify_pair(W[a],W[a],Q[0])


def test_valid_weights():
    assert all(np.isfinite(v).all() and v.min()>=0 and v.max()<=1 for v in W.values())


def test_test_archive_refused():
    with pytest.raises(ValueError):
        training_data([make_panel("gaussian",130060)],"cpu",1300)


def test_isolated_streams():
    train,test = make_panel("gaussian",130000),make_panel("gaussian",130060)
    split_signature([train],[test])
    assert str(role_seed(train.key,"finite_history",0)) not in reference_roots([test])
    with pytest.raises(ValueError):
        split_signature([train],[train])


def frame():
    return pd.DataFrame([dict(data_seed=1300,method=m,model_seed=s,parameters=72736,updates=160,
                          skipped=0,split_hash="x",label_sha="y",train_sha="z",initialization=s,
                          schedule=s,train_panels=120) for m in METHODS for s in PLAN["model_seeds"]])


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
        data.loc[0,k] = -1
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
    bank = make_panel("gaussian",130060)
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
