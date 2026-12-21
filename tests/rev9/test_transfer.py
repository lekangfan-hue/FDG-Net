"""Post-freeze implementation checks. Use temporary output and no held-out test targets."""
import numpy as np
import torch
import pytest
from experiments.rev9 import forecast as f

def test_group_tail_and_no_future(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'root',lambda:tmp_path)
    n='ETTh1'
    data=f.read(f.cache(n,'all'))
    # Use training-only fitted statistics and initialized encoder fixtures, never G checkpoints.
    seed=f.SEEDS[0]
    cols=f.groupcols(data['x'].shape[1])
    assert cols[-1].tolist()==[4,5,6,0]
    for i,group in enumerate(cols):
        d=f.pgroup(data,group)
        ctx=f.features(d,np.array([],int))
        b=tmp_path/'pretrain'/n/str(i)
        b.mkdir(parents=True)
        f.save(b/'train.npz',cols=group,cuts=d['cuts'],**{k:ctx[k] for k in ['mu','sigma','loc','sd']})
        f.seal(b/'complete.json',[b/'train.npz'])
        a=b/'I'/str(seed)
        a.mkdir(parents=True)
        model=f.fav.initialize(f.branch('I'),seed,'cpu')
        torch.save(model.state_dict(),a/'model.pt')
        f.seal(a/'done.json',[a/'model.pt'])
    t=int(data['bounds'][1])+16
    first=dict(data,x=data['x'][:t+15].copy())
    second=dict(first,x=first['x'].copy())
    second['x'][t:]+=100
    z=f.frozen_features(first,n,'I',seed,'cpu')
    diff=f.frozen_features(second,n,'I',seed,'cpu')
    assert z.shape==(len(first['x'])-7,2,32)
    assert torch.equal(z[:t-7],diff[:t-7])
    assert not torch.equal(z[t-7:],diff[t-7:])
    assert torch.equal(z,f.frozen_features(first,n,'Random',seed,'cpu'))

def test_mask_duplicate_channels():
    class Zero(torch.nn.Module):
        def forward(self,x,*args):return torch.zeros(len(x),3,7)
    net=f.Extended(Zero(),7,3)
    with torch.no_grad():
        net.b[1,3::4]=20
    v=net(torch.zeros(2,96,7),None,torch.ones(2,2,32))
    assert v.shape==(2,3,7) and not torch.count_nonzero(v)
    v.sum().backward()
    assert not torch.count_nonzero(net.w.grad[1,:,3::4])

def test_epoch_recovery(tmp_path,monkeypatch):
    # Tiny test harness with the actual Fredformer. Substitute a reserved validation
    # slice for the output split to test serialization without evaluating test data.
    dev=f.env()
    n,h,seed='ETTh1',96,f.SEEDS[0]
    data,x,mark=f.dataset(n,h,dev)
    data=dict(data,train96=data['train96'][:32],val96=data['val96'][:32],test96=data['val96'][400:419])
    monkeypatch.setattr(f,'dataset',lambda *a:(data,x,mark))
    orig=f.backbone
    def small(*args):
        net,cfg=orig(*args)
        return net,dict(cfg,batch_size=16,train_epochs=3,patience=3,lradj='type1')
    monkeypatch.setattr(f,'backbone',small)
    base=tmp_path/'uninterrupted'
    monkeypatch.setattr(f,'root',lambda:base)
    f.fit_task(n,h,'DF',seed,dev)
    rel=f.Path('P')/n/str(h)/'DF'/str(seed)
    clean=base/rel
    base=tmp_path/'resumed'
    atomic=f.atomic
    def stop(path,writer):
        atomic(path,writer)
        if path.name=='resume.pt':raise InterruptedError
    monkeypatch.setattr(f,'atomic',stop)
    with pytest.raises(InterruptedError):
        f.fit_task(n,h,'DF',seed,dev)
    monkeypatch.setattr(f,'atomic',atomic)
    f.fit_task(n,h,'DF',seed,dev)
    b=base/rel
    assert f.verify(b/'done.json')['origins']==19
    for key,arr in f.read(clean/'origins.npz').items():
        np.testing.assert_array_equal(arr,f.read(b/'origins.npz')[key])
    for field in ['train','val','lr']:
        np.testing.assert_array_equal(f.pd.read_csv(b/'epochs.csv')[field],f.pd.read_csv(clean/'epochs.csv')[field])
    assert not (b/'resume.pt').exists()
