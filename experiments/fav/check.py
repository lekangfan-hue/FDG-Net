"""Second implementation of test scoring, state fingerprints and inference checks."""
from .analysis import *
from experiments.rag_net_variance_attribution.crosscheck import exact_probability
from .real import NAMES,NEW,location

def state(loc):
    rec=verify(loc)
    state=torch.load(loc.parent/'model.pt',map_location='cpu',weights_only=True)
    h=hashlib.sha256()
    for name,value in state.items():
        h.update(name.encode())
        h.update(value.contiguous().numpy().tobytes())
    assert h.hexdigest()==rec['final_state']
    assert sum(t.numel() for t in state.values())==rec['parameters']
    return rec

def recover(s):
    b=folder(s)
    r=read(b/'oracle.npz')
    ctx=read(b/'context.npz')
    assert np.array_equal(ctx['keys'][:,2].astype(int),r['data_seed'])
    assert list(r['mechanism'])==MECH
    refs={f:read(b/f/'ref.npz') for f in F}
    rows=[]
    for key in [*GRID,*F]:
        d=pool(s,key)
        g=d['U'].mean(2)
        v=(g[:,:,K]-g[:,:,J]).var(1,ddof=1)/24
        np.testing.assert_allclose(d['variance'],v,atol=1e-13,rtol=1e-9)
        if key in F:
            assert set(d['keep'])==set(np.flatnonzero(np.array(MECH[:120])!=key))
        source=d['keep'] if key in F else np.arange(120)
        psi=statistics(ctx['raw_x'][source]).reshape(-1,11)
        norm=read(b/'normalized'/(key+'.npz'))
        np.testing.assert_allclose(psi.mean(0),norm['mean'])
        np.testing.assert_allclose(psi.std(0).clip(1e-8),norm['std'])
    for key,arm,scale in tasks(s):
        for model in PLAN['models']:
            loc=dest(s,model,key,arm,scale)
            rec=state(loc/'complete.json')
            out=read(loc/'outputs.npz')
            assert np.isfinite(out['loss']).all()
            assert len(out['loss'])==rec['updates']==160
            assert np.array_equal(np.bincount(out['order'].ravel()),np.full(96 if key in F else 120,20))
            ref=refs[key] if key in F else r
            i,j,k=ref['triplets']
            z=out['z'][-(4 if key in F else 20):].astype(float)
            dist=lambda q:np.linalg.norm(z[:,q]-z[:,i],axis=-1)
            hit=1+np.sign(ref['oracle_gap'][-len(z):])*np.sign(dist(k)-dist(j))
            for mech,wins in zip([key] if key in F else F,hit.reshape(-1,4,168)):
                rows.append(dict(seed=s,model=model,key=key,arm=arm,scale=scale,mechanism=mech,hits2=int(wins.sum())))
    return rows

def main():
    rows=[]
    for s in SEEDS:
        rows.extend(recover(s))
        print(s,'verified',flush=True)
    raw=pd.DataFrame(rows)
    export('integer_results',raw)
    t=load('scores').query("split=='test'")
    both=t.merge(raw,validate='one_to_one')
    assert len(both)==len(t)==len(raw)
    np.testing.assert_allclose(both.accuracy,both.hits2/1344,atol=1e-14)
    wide=raw.query("key=='center' and scale=='S0'").groupby(['seed','arm']).hits2.sum().unstack()
    stat=load('primary_statistics').set_index('contrast')
    rng=np.random.default_rng(126305)
    ids=rng.integers(0,30,(10000,30))
    ps=[]
    for name in PLAN['primary']:
        a,b=name.split('-')
        z=(wide[a]-wide[b]).to_numpy()
        prob=exact_probability(z.tolist())
        x=z/13440
        lo,hi=np.percentile(np.sum(z[ids],axis=1)/(30*13440),[2.5,97.5])
        q=stat.loc[name]
        np.testing.assert_allclose(load('primary_pairs')[name],x,atol=1e-14)
        np.testing.assert_allclose([q['mean'],q.low,q.high,q.p,q.dz,q.positive],
            [x.mean(),lo,hi,prob,x.mean()/x.std(ddof=1),np.sum(z>0)],atol=1e-13,rtol=1e-12)
        ps.append(prob)
    order=np.argsort(ps)
    adj=np.minimum(1,np.maximum.accumulate(np.sort(ps)*np.arange(7,0,-1)))
    np.testing.assert_allclose(stat.holm.to_numpy()[order],adj,atol=1e-14)
    for name in NAMES:
        for arm in NEW:
            for seed in PLAN['real']['seeds']:
                state(location(name,seed,arm))
    for fam,n in [('primary',7),('components',7),('external',4),('mechanism',35),('scale',6),
                  ('budget',23),('margin',12),('transfer',28),('downstream',30)]:
        assert len(load(fam+'_statistics'))==n
    # Rebuild downstream period effects directly from the time-indexed archive.
    obs=pd.read_csv(OUT/'downstream_origins.csv.gz').query("split=='test' and task!='direct'")
    table=load('downstream_statistics')
    for (name,task),p in obs.groupby(['dataset','task']):
        w=p.groupby(['period','origin','method']).es.mean().unstack()
        for row in table[(table.dataset==name)&(table.task==task)].itertuples():
            delta=(w[row.control]-w.I).groupby(level=0).mean()
            np.testing.assert_allclose(delta.mean(),row.mean,atol=1e-13)
    write_json(OUT/'independent_audit.json',dict(test_rows=len(raw),synthetic=3480,real=75,states=3555,
        primary_recomputed=7,bootstrap_recomputed=7,exact_dp=7,downstream_means=30,passed=True))
    print('Independent checks passed.')

if __name__=='__main__':
    main()
