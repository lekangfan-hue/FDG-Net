"""Synthetic unit checks; no access to the raw archives required."""
import pytest
import copy
from experiments.matc.train import *
from experiments.matc.scale import normalize_weight,weights
from experiments.matc.gmm import compare
from experiments.matc.audit import roots
from experiments.matc.statistics import wide_scores,estimate
from experiments.fsv.teacher import summaries
from experiments.rag_net_v1.evaluate import make_targets

def fake(n=120):
    rng=np.random.default_rng(1802)
    return dict(pairs=rng.normal(size=(n,28)),variance=rng.lognormal(size=(n,168)))

@pytest.mark.parametrize('a',[.5,2,3.7])
def test_transform(a):
    u=np.random.default_rng(29).normal(size=(24,5,28))
    d=summaries(u,u,13)
    e=summaries(a*u,a*u,13)
    np.testing.assert_array_equal(e['y'],d['y'])
    np.testing.assert_allclose(e['mean'],d['mean']*a)
    np.testing.assert_allclose(e['variance'],d['variance']*a**2)
    np.testing.assert_allclose(e['z'],d['z'])
    assert np.array_equal(np.sign(u[...,K]-u[...,J]),np.sign(a*u[...,K]-a*u[...,J]))

def test_native():
    w=weights(fake())
    np.testing.assert_array_equal(w['S1'],w['S0'])
    assert np.max(abs(w['S0']-w['S2']))>.01

@pytest.mark.parametrize('arm',['S4','S5'])
def test_scales(arm):
    d=fake()
    a=np.random.default_rng(2).uniform(.1,9,size=(120,1))
    if arm=='S4':
        a=np.repeat(a[:5],24,0)
    p,v=d['pairs'],d['variance']
    actual=normalize_weight(p*a,v*a*a,arm)
    np.testing.assert_allclose(actual,normalize_weight(p,v,arm))
    assert np.all(normalize_weight(0*p,v,arm)==1)
    assert np.all(normalize_weight(p,0*v,arm)==1)
    with pytest.raises(AssertionError):
        normalize_weight(p+np.nan,v,arm)

def test_isolation():
    y=np.ones(4)
    for arm in ['A','B','N','U']:
        with pytest.raises(ValueError):
            targets(arm,y,-y)
        assert targets(arm,y) is y
    for arm in ['C','D','E','F','G1','O']:
        with pytest.raises(ValueError):
            targets(arm,y)
        assert np.all(targets(arm,y,-y)==-1)

def test_factorial_and_reversal():
    w=torch.tensor(np.linspace(.01,1,15*168).reshape(15,1,168))
    rev=reverse_map(w.numpy())
    a,b,c,d,e,f=[batch_weights(w,k,rev) for k in 'ABCDEF']
    assert torch.equal(a,c) and torch.equal(b,d) and torch.equal(e,w)
    torch.testing.assert_close(f,b.reshape(5,-1).flip(0).reshape_as(b))
    np.testing.assert_array_equal(rev[rev],np.arange(5))
    valid=w>.11
    assert torch.equal(b*valid,d*valid)
    torch.testing.assert_close(d.sum(),f.sum())

@pytest.mark.parametrize('model',PLAN['models'])
def test_exposure(model):
    joint=schedule(model)
    for i in range(5):
        single=schedule(model,i)
        np.testing.assert_array_equal(single,joint[:,3*i:3*i+3])
        assert single.shape==(160,3)
        assert (np.bincount(single.ravel()-i*24)==20).all()
        assert single.min()==i*24 and single.max()==24*i+23
    assert joint.max()<120

def test_probe_unchanged():
    torch.set_num_threads(1)
    x=torch.randn(15,8,8,4)
    c=torch.randn(15,8,4)
    net=fresh(x,c,123)
    opt=torch.optim.AdamW(net.parameters(),**H['optimizer'])
    q=torch.tensor(Q)
    y=torch.ones(15,1,168)
    w=y.clone()
    loss=ranking_loss(predicted_gaps(embeddings(net,x,c),q),y,w,.15)
    assert update(opt,loss)
    original=copy.deepcopy(opt.state_dict())
    params=state_digest(net)
    grad=flat(p.grad for p in net.parameters())
    rng=torch.get_rng_state()
    snap=snapshot(net,x,c,q,y,w,torch.arange(15))
    assert snap['grad'].shape==(5,72736)
    assert params==state_digest(net) and net.training
    assert torch.equal(grad,flat(p.grad for p in net.parameters()))
    torch.testing.assert_close(original,opt.state_dict(),rtol=0,atol=0)
    assert torch.equal(rng,torch.get_rng_state())

def test_quadratic():
    bank=make_panel('gaussian_mixture',998231)
    r,_=make_targets([bank],torch.device('cpu'))
    x,c=raw_features([bank])
    from experiments.matc import gmm
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gmm,'MECH',['gaussian_mixture'])
        ix,m,err,pi,q,sq,eig=compare(dict(raw_x=x,raw_c=c,scale=bank.scales),r)
    assert not np.allclose(pi,q)
    assert eig[1]>0 and err<1e-9
    np.testing.assert_allclose(sq,r['reference_distance']**2,atol=1e-8,rtol=0)
    np.testing.assert_array_equal(np.sign(sq[:,K]-sq[:,J]),np.sign(r['oracle_gap']))

def test_streams_and_no_leak():
    a,b=list(roots(1601)),set(roots(1501))
    assert len(a)==len(set(a)) and not set(a)&b
    panel=make_panel('gaussian',160100)
    held=make_panel('gaussian',160160)
    assert split_signature([panel],[held])
    with pytest.raises(ValueError):
        split_signature([panel],[panel])
    x=np.random.default_rng(91).normal(size=(145,8,8,4))
    base=features(x)
    x[120:]+=1e3
    np.testing.assert_array_equal(base[:120],features(x)[:120])

def test_independent_means():
    data=pd.DataFrame([dict(seed=s,mechanism=f,model=m,arm='A',accuracy=float(m==126001),
        split='test') for s in SEEDS for f in F for m in PLAN['models']])
    w=wide_scores(data)
    assert len(w)==30 and (w.A==.5).all()
    result=estimate(w.A)
    assert result['p']==2**-29 and result['positive']==30
    with pytest.raises(AssertionError):
        wide_scores(pd.concat([data,data]))
    with pytest.raises(AssertionError):
        estimate(pd.Series(np.zeros(60)))

def test_gmm_family_uses_gmm_on_both_sides():
    rows=[dict(seed=s,mechanism=f,model=m,arm=k,accuracy=(.5 if f==F[1] else .95),
               split='test') for s in SEEDS for m in PLAN['models'] for f in F
          for k in ('A','N','SingleU','SingleN','C','G2')]
    w=wide_scores(pd.DataFrame(rows))
    assert (w.SingleU==w.A_gmm).all() and (w.SingleN==w.N_gmm).all()
    assert (w.G2==w.C_gmm).all() and (w.A>w.A_gmm).all()
