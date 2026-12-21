import pytest
from experiments.rev9.geometry import *
from experiments.rev9.forecast import pgroup,Extended
from experiments.rev9.protocol import config_p,joblist

@pytest.mark.parametrize('n',NAMES)
def test_real_files_and_time(n):
    d=read(cache(n))
    x=read(cache(n,'all'))
    assert x['x'].shape[1]==config_p(n,horizons(n)[0])['enc_in']
    assert len(d['cols'])==4
    assert d['cuts'][-1]==len(x['x'])
    assert np.all(np.diff(x['dates'])>0)
    for j in range(5):
        tr=d[f'train{j}']
        assert len(np.unique(tr))==192 and tr.min()>=d['cuts'][j+1] and tr.max()+16<=d['cuts'][j+2]
        assert d[f'past{j}'].max()+15<tr.min()
    for part in ['val','test']:
        for block in [8,16]:
            key=part+str(block)
            ix=d[key]
            assert (np.diff(ix)>=16).all()
            mask=d[key+'num']%3
            sets=[set((ix[mask==j,None]+np.arange(16)).ravel()) for j in range(3)]
            assert not any(a&b for a,b in itertools.combinations(sets,2))
            assert np.isfinite(d['x'][ix[:,None]+np.arange(16)]).all()
    for h in horizons(n):
        for j,split in enumerate(['train','val','test']):
            ix=x[split+str(h)]
            assert (ix+96>=x['bounds'][j]).all() and ix.max()+96+h<=x['bounds'][j+1]
    for cols in groupcols(x['x'].shape[1]):
        g=pgroup(x,cols)
        assert g['train4'].max()+16<=x['bounds'][1]
def test_perturb():
    d=read(cache('ETTh1'))
    t=d['val8'][0]
    b=dict(d,x=d['x'].copy())
    b['x'][t+8:]+=1000
    for k in ('x','stats','placebo'):
        np.testing.assert_array_equal(features(d,[t])[k],features(b,[t])[k])
    # Replay the complete real training teacher on original and changed futures.
    dev=env()
    a=teacher(d,'ETTh1',dev)
    altered=teacher(b,'ETTh1',dev)
    for k in a:np.testing.assert_array_equal(a[k],altered[k])
    u=a['U'].mean(2)
    g=u
    from experiments.fsv.base import J,K
    np.testing.assert_allclose((g[:,:,K]-g[:,:,J]).var(1,ddof=1)/24,a['variance'],atol=1e-13)
def test_signed_u():
    x=np.array([[0],[1],[0],[1]],float)
    d=cdist(x,x)
    assert reference(d,np.eye(2).repeat(2,axis=1))[0,1]==-1
def test_tie():
    a=squareform([1.,2.,3.,4.,5.,6.])
    assert np.isclose(rga(a,a),1) and np.isclose(rga(a,np.zeros_like(a)),.5)
    assert len(gap(np.zeros((8,8))))==168 and sign(np.array([1e-13]))[0]==0
def test_scales_and_control():
    rg=np.random.default_rng(45)
    d=dict(y=np.ones((120,168)),mean=np.ones((120,168)),pairs=rg.normal(size=(120,28)),variance=rg.random((120,168)))
    order=schedule(SEEDS[0])
    assert np.array_equal(coef('F',d,order)[1],coef(STRONG,d,order)[1])
    assert state_digest(fav.initialize(branch(STRONG),5,'cpu'))==state_digest(fav.initialize(branch('I'),5,'cpu'))
    for arm in ['A','F','G','I',STRONG]:
        for k in ['random','uniform','wide','cycle']:
            np.testing.assert_allclose(coef(arm,d,order)[1],coef(arm,rescale(d,k),order)[1],atol=1e-10,rtol=1e-8)
    d['pairs'][0]=0
    assert fav.terms(d['pairs'],d['variance'],d['y']!=0)[-1][0]==1
def test_paired():
    numbers=np.arange(72)
    w=cycle_weights(numbers,991,100)
    assert np.array_equal(w,cycle_weights(numbers,991,100)) and (w.sum(1)==24).all()
    obs=w[:,numbers//3]
    assert np.array_equal(obs[:,::3],obs[:,1::3]) and np.array_equal(obs[:,::3],obs[:,2::3])
def test_missing_neighbor():
    z=np.arange(100,dtype=float)[:,None]
    z[16]=np.nan
    assert valid_starts(z,0,100,16,16).tolist()==[0,32,48,64,80]
    ids=neighbors(np.arange(500),np.arange(500))
    assert len(ids)==32 and (np.diff(ids)>=8).all()
def test_recovery(tmp_path):
    f=tmp_path/'x.npz'
    save(f,x=np.arange(4))
    p=tmp_path/'ok.json'
    seal(p,[f])
    verify(p)
    f.write_bytes(b'incomplete')
    with pytest.raises(AssertionError):verify(p)
def test_jobs():
    j=joblist()
    assert len(j[j.stage=='main'])==450 and len(j[j.stage=='P1'])==216 and len(j[j.stage=='P2'])==540
    assert len(j)==len(j.drop_duplicates())
def test_reconstruction():
    # Constructed fixture only. Identical embeddings must give zero paired differences.
    rng=np.random.default_rng(19)
    num=np.repeat(np.arange(24),8)
    m=np.array([[((num%3)==r)&((np.arange(len(num))%4)==j) for j in range(4)] for r in range(3)])
    dist=cdist(np.arange(192)[:,None],np.arange(192)[:,None])
    v=rng.random((5,960+192,32))
    bank={a:v for a in ARMS}
    out,w=boot('test',num,m,dist,bank,8)
    assert np.nanmax(abs(out))<1e-12
    ix=np.repeat(np.arange(192),w[0,num//3].astype(int))
    ref=reference(dist[np.ix_(ix,ix)],m[1][:,ix])
    assert np.isfinite(ref).all()
