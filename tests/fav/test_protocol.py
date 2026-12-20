import pytest
from experiments.fav.run import *
from experiments.fav.stats import collapse,infer
from experiments.fsv.train import balance
from experiments.matc.train import features
from experiments.matc.scale import normalize_weight

def data():
    rng=np.random.default_rng(10203)
    return dict(pairs=rng.normal(size=(120,28)),variance=rng.lognormal(size=(120,168)),
        y=rng.choice([-1.,1.],size=(120,168)))

@pytest.mark.parametrize('name',SCALES[1:])
def test_panel_scale_invariance(name):
    d=data()
    p,v,y=d['pairs'],d['variance'],d['y']
    a=factors(name)[:,None]
    t=terms(p,v,y!=0)
    tt=terms(a*p,a*a*v,y!=0)
    np.testing.assert_allclose(tt[0],t[0]*a[:,0]**2,rtol=1e-12)
    for l,h in zip(t[1:],tt[1:]):
        np.testing.assert_allclose(l,h,rtol=1e-12)
    np.testing.assert_allclose(t[3],normalize_weight(p,v,'S5'))

def test_weight_invariance():
    order=schedule(126001,5)
    for k in 'GI':
        for name in SCALES[1:]:
            np.testing.assert_allclose(inputs(k,data(),order,name)[1],inputs(k,data(),order)[1],rtol=1e-12)

def fixture(name):
    torch.manual_seed(19)
    z=torch.randn(15,8,32,dtype=torch.float64,requires_grad=True)
    y,w=inputs('G',data(),np.arange(120).reshape(8,15),name)
    l=loss(z,torch.tensor(Q),torch.tensor(y[:15]),torch.tensor(w[0]))
    return l.detach(),torch.autograd.grad(l,z)[0]

def test_loss_invariance():
    for name in SCALES[1:]:
        torch.testing.assert_close(fixture(name)[0],fixture('S0')[0],rtol=1e-12,atol=1e-12)

def test_gradient_invariance():
    for name in SCALES[1:]:
        torch.testing.assert_close(fixture(name)[1],fixture('S0')[1],rtol=1e-12,atol=1e-12)

def test_degenerate_scale():
    d=data()
    p,v,y=d.values()
    p[0]=0
    assert terms(p,v,y!=0)[4][0]==1
    assert (terms(p,v*0,y!=0)[4]==1).all()
    assert (terms(p*0,v,y!=0)[4]==1).all()

def test_panel_mass_conservation():
    d=data()
    d['y'][0,:160]=0
    d['y'][2]=0
    order=np.arange(120).reshape(8,15)
    w=inputs('G',d,order)[1]
    mass=terms(d['pairs'],d['variance'],d['y']!=0)[-1][order]
    np.testing.assert_allclose(w.sum(2),mass/mass.sum(1,keepdims=True))
    assert (w[0,0,:160]==0).all() and (w[0,2]==0).all()
    np.testing.assert_allclose(w[0,0,160:],w[0,0,160])

def test_group_label_free():
    d=data()
    ix=schedule(126001,5)
    for arm in 'EFGI':
        _,w=inputs(arm,d,ix)
        d['mechanism']=np.arange(120)[::-1]
        np.testing.assert_array_equal(w,inputs(arm,d,ix)[1])

def test_train_only_standardization():
    rng=np.random.default_rng(99)
    x=rng.normal(size=(145,8,8,4))
    for n in (96,120):
        first=channels(x,x,n)
        y=x.copy()
        y[n:]*=1000
        second=channels(y,y,n)
        for l,r in zip(first,second):
            np.testing.assert_allclose(l[:n],r[:n])

def test_feature_correctness():
    x=np.random.default_rng(31).normal(size=(145,8,8,4))
    z=statistics(x)
    assert z.shape==(145,8,11)
    mu=z[24:48].mean((0,1))
    np.testing.assert_allclose((z-mu)/z[24:48].std((0,1)),features(x))

def test_no_oracle_leakage():
    d=data()
    ix=schedule(126001,5)
    w=inputs('I',d,ix)
    d.update(oracle_gap=-d['y'],posterior=np.nan,stable=None)
    for a,b in zip(w,inputs('I',d,ix)):
        np.testing.assert_array_equal(a,b)
    z=next(iter(d.values()))
    full={k:np.concatenate([v,v[:25]]) for k,v in data().items()}
    before=inputs('G',full,ix)
    for v in full.values():
        v[120:]*=555
    for a,b in zip(before,inputs('G',full,ix)):
        np.testing.assert_array_equal(a,b)

def test_parameter_budget():
    models=[initialize(kind(k),126001,torch.device('cpu')) for k in 'AGHIJK']
    assert [sum(t.numel() for t in net.parameters()) for net in models]==[72736,72736,75216,75216,75216,2848]
    assert state_digest(models[0].raw)==state_digest(models[3].raw)
    assert len({state_digest(net) for net in models[2:5]})==1

def test_schedule_matching():
    for m in PLAN['models']:
        np.testing.assert_array_equal(schedule(m,5),balance(m))
        for n in [4,5]:
            ix=schedule(m,n)
            assert ix.shape==(160,3*n) and (np.bincount(ix.ravel())==20).all()
            assert (ix//24==np.repeat(np.arange(n),3)).all()
    assert sum(len(list(tasks(s)))*2 for s in SEEDS)==3480

def test_seed_independence():
    x=json.loads((OUT/'streams.json').read_text())
    assert x['collisions']==0 and x['fresh_histories']==34800
    assert len(set(v['raw_x'] for v in x['manifest']))==30
    assert len(set(v['sha256'] for v in x['manifest']))==30

def example():
    return pd.DataFrame([dict(seed=s,model=m,arm='A',a=float(m==126002)) for s in SEEDS for m in PLAN['models']])

def test_paired_statistics():
    g=collapse(example(),['arm'],['a']).set_index('seed').a
    assert infer(g)['p']==2**-29 and infer(g)['mean']==.5

def test_no_pseudo_replication():
    with pytest.raises(AssertionError):
        collapse(pd.concat([example(),example()]),['arm'],['a'])
    with pytest.raises(AssertionError):
        infer(example().set_index('seed').a)
