"""One shared center pool. Transform identical trajectories at each source-only scale."""
import sys
from experiments.fsv import teacher as t, grid
from .audit import *

def center(s,panels,ctx,dev):
    b=folder(s)
    receipt=b/'center.json'
    if receipt.exists():
        verify(receipt)
        return
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fam=np.array(MECH)
    draws=np.stack([np.concatenate([p.draw(i,OLD["normalization_draws"],"normalization")
                    for i in range(8)]) for p in panels[:120]])
    folds={}
    for f in F:
        keep=np.flatnonzero(fam[:120]!=f)
        test=np.flatnonzero(fam[125:]==f)+125
        scale=draws[keep].reshape(-1,4).std(0).clip(1e-5)
        folds[f]=(keep,test,scale,[])
    np.testing.assert_array_equal(draws.reshape(-1,4).std(0).clip(1e-5),ctx['scale'])
    rows=[]
    files=[]
    em=0.
    energy=stats=foldtime=0.
    for i,p in enumerate(panels):
        fit=t.fit_weights(t.historical_likelihoods(p,32,B),CFG['em'])
        assert fit.converged.all(),(s,i)
        em=max(em,fit.final_change.max())
        cloud=t.future_clouds(p,fit.weights,C,32)
        tick=time.perf_counter()
        v,u=t.estimate(cloud,ctx['scale'],dev)
        energy+=time.perf_counter()-tick
        tick=time.perf_counter()
        item=t.summaries(v,u,stream_seed("bootstrap",s,"A",32,32,i))
        rows.append(dict(**item,U=u,V=v,residual=fit.final_change))
        stats+=time.perf_counter()-tick
        if i<120:
            tick=time.perf_counter()
            for keep,test,scale,items in folds.values():
                if i in keep:
                    v,u=t.estimate(cloud,scale,dev)
                    g=t.summaries(v,u,stream_seed("fold",s,i))
                    items.append(dict(U=u,**{k:g[k] for k in ('pairs','variance','mean','y')}))
            foldtime+=time.perf_counter()-tick
    def store(loc,data,**extra):
        save(loc,**{k:np.stack([v[k] for v in data]) for k in data[0]},**extra)
        files.append(loc)
    store(b/'center.npz',rows)
    ref_seconds=0.
    for f,(keep,test,scale,entries) in folds.items():
        assert len(entries)==96 and len(test)==4
        store(b/f/'pool.npz',entries,keep=keep,test=test,scale=scale)
        tick=time.perf_counter()
        target,checks=t.make_targets([replace(panels[i],scales=scale) for i in test],dev)
        assert target['reference_passed'].all()
        save(b/f/'ref.npz',**target)
        files.append(b/f/'ref.npz')
        ref_seconds+=time.perf_counter()-tick
    seal(receipt,files,seed=s,seconds=time.perf_counter()-start,fold_seconds=foldtime,
        fold_reference_seconds=ref_seconds,energy_seconds=energy,stat_seconds=stats,
        draws=145*8*24*5*32,train_draws=120*8*24*5*32,histories=145*8*24*32,
        max_em=float(em),gpu_mb=torch.cuda.max_memory_allocated()/2**20,
        rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

def prepare(s,dev):
    manifest=json.loads((OUT/'streams.json').read_text())
    assert manifest['collisions']==0 and json.loads((OUT/'seed_audit.json').read_text())['hits']==0
    entry=manifest['manifest'][s-1701]
    assert hashlib.sha256(b''.join(i.to_bytes(16,'big') for i in streams(s))).hexdigest()==entry['sha256']
    t.path=grid.path=folder
    grid.banks=banks
    grid.P=dict(P,grid=[8,128])
    panels=banks(s)
    ctx=t.context(s,panels,dev)
    assert pack(ctx['raw_x'])==entry['raw_x'] and pack(ctx['raw_c'])==entry['raw_c']
    t.oracle(s,panels,ctx,dev)
    assert read(folder(s)/'oracle.npz')['reference_passed'].all()
    center(s,panels,ctx,dev)
    print(s,'center ready',time.strftime('%T'),flush=True)
    for m in [8,128]:
        grid.make_grid(s,dev,m)
    print(s,'samples complete',time.strftime('%T'),flush=True)

if __name__=='__main__':
    dev=device()
    for s in sys.argv[1:]:
        prepare(int(s),dev)
