import inspect
import numpy as np
import pandas as pd
import pytest
import torch
from experiments.rag_net_v1.common import SMOKE as S
from experiments.rag_net_v1.build_supervision import (
    panels, split_signature, training_archive, METHODS, normalize, raw_features,
)
from experiments.rag_net_v1.train import train_all, verify_runs
from fdgnet.rag_net.training import fit


def test_train_interface_does_not_accept_test_oracle():
    assert list(inspect.signature(fit).parameters)==["x","c","triples","y","w","seed","cfg"]
    assert list(inspect.signature(train_all).parameters)==["archive","budget","device","split_hash"]
    with pytest.raises(ValueError):
        training_archive(panels("test"),"cpu")


def test_disjoint_fixed_conditions_and_reproducible_panels():
    a,b = panels("train"),panels("test")
    assert split_signature(a,b)==split_signature(panels("train"),panels("test"))
    assert all(len(np.unique(row.conditions,axis=0))==1 for row in a+b)
    with pytest.raises(ValueError):
        split_signature(a,b+[a[0]])


def test_budget_and_schedule_verifier():
    budget = dict(M=16,R=8,B=24,C=5,anchors=96,triplets=2016,history_windows=36864,train_panels=12,
                  future_trajectories=92160,future_draw_calls=2304,normalization_trajectories=24576,
                  normalization_draw_calls=96)
    rows = [dict(method=m,model_seed=s,initialization=str(s),schedule=str(s),split_hash="a",
                 train_sha256="b",parameters=1,updates=24,skipped=0,**budget)
            for m in METHODS for s in S["model_seeds"]]
    frame = pd.DataFrame(rows)
    verify_runs(frame)
    for k in ["M","R","B","C","initialization","updates","split_hash","train_sha256","schedule"]:
        changed = frame.copy()
        changed.loc[0,k] = "changed" if changed[k].dtype.kind=="O" or isinstance(changed.loc[0,k],str) else -1
        with pytest.raises(ValueError):
            verify_runs(changed)


def test_cpu_reproduction_and_all_five_supervisions():
    train = panels("train")
    data,_,budget = training_archive(train,"cpu")
    assert budget["triplets"]==2016 and budget["future_trajectories"]==92160
    assert data["gaps"].shape == (12,24,5,168)
    assert not any("oracle" in k or "reference" in k for k in data)
    for m in METHODS:
        y,w = data[m+"_y"],data[m+"_w"]
        assert y.shape==w.shape and y.shape[0]==12 and y.shape[-1]==168
        assert np.isfinite(w).all() and not w[y==0].any()
    assert np.array_equal(data["RAG-Net_y"],data["U-Shuffled_y"])
    x,c = [torch.as_tensor(v[:2],dtype=torch.float32) for v in normalize(*raw_features(train),data)]
    labels = [torch.tensor(data["RAG-Net_"+k][:2],dtype=torch.float32) for k in ("y","w")]
    def one():
        return fit(x,c,torch.as_tensor(data["triples"]),*labels,94301,dict(S,epochs=1))[1:]
    assert one()==one()
