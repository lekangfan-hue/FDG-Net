"""Full-parameter directional diagnostics on the common, static training probe."""
from .common import *
from .statistics import family
from .train import schedule
from experiments.fsv.metrics import ranking

def details(seed,model,arm,d,ref):
    path=work(seed)/'fit'/f'{arm}_{model}'
    receipt=verify(path.with_suffix('.json'))
    v=read(path.with_suffix('.vectors.npz'))
    assert int(v['theta_sizes'].sum())==receipt['parameters']==72736
    ix=schedule(model)[0]
    truth=np.sign(ref['oracle_gap'][ix])
    y=truth if arm in ('C','D') else d['y'][ix]
    probe_w=d['w'][ix].reshape(5,-1) if arm in ('N','D') else np.ones((5,504))
    if arm=='D':
        probe_w=np.broadcast_to(probe_w.mean(1,keepdims=True),probe_w.shape)
    for i,step in enumerate(PLAN['diagnostics']):
        g,delta=v['grad'][i].astype(float),v['delta'][i].astype(float)
        assert g.shape==(5,72736) and delta.shape==(72736,)
        norms=np.linalg.norm(g,axis=1)
        unit=g/norms[:,None]
        gram=unit@unit.T
        np.testing.assert_allclose(np.diag(gram),1,atol=1e-12)
        cos=gram[np.triu_indices(5,1)]
        z=v['probe_z'][i]
        dist,pred=ranking(z)
        gap=dist[:,K]-dist[:,J]
        loss=np.logaddexp(0,-y*gap/H['temperature']).reshape(5,-1)
        shares=v['share'][i].astype(float)
        np.testing.assert_allclose(shares,probe_w.sum(1)/probe_w.sum(),atol=1e-6)
        np.testing.assert_allclose(v['probe_loss'][i],(loss*probe_w).sum(1)/probe_w.sum(1),atol=2e-6)
        local=np.linalg.norm(delta)
        dots=g@delta
        coss=dots/(norms*local)
        weighted=g*shares[:,None]
        total=weighted.sum(0)
        assert np.isfinite(coss).all()
        for j,f in enumerate(F):
            sl=slice(3*j,3*j+3)
            yield dict(seed=seed,model=model,arm=arm,step=step,mechanism=f,
                share=shares[j],grad_norm=norms[j],contribution_norm=norms[j]*shares[j],
                update_norm=local,dot=dots[j],contribution_dot=dots[j]*shares[j],
                descent_cos=-coss[j],total_norm=np.linalg.norm(total),total_dot=total@delta,
                training_loss=v['probe_loss'][i,j],label_accuracy=score_sign(y[sl],pred[sl]).mean(),
                oracle_accuracy=score_sign(truth[sl],pred[sl]).mean(),
                negative_fraction=(cos<0).mean(),mean_cos=cos.mean(),
                **{'cos_'+name:gram[j,k] for k,name in enumerate(F)})

def run():
    rows=[]
    for s in SEEDS:
        x,d,r=load(s)
        for model in PLAN['models']:
            for k in ('A','N','C','D'):
                rows.extend(details(s,model,k,d,r))
    data=pd.DataFrame(rows)
    assert len(data)==7200
    write_csv(OUT/'gradient_diagnostics.csv',data)
    measures=list(data.columns[5:])
    g=data.groupby(['arm','step','mechanism'])[measures].mean().reset_index()
    write_csv(OUT/'gradient_mechanisms.csv',g)
    out=g.groupby(['arm','step'])[measures[:14]].mean()
    write_csv(OUT/'gradient_summary.csv',out.reset_index())
    diffs={}
    for v in ('negative_fraction','mean_cos'):
        by=data.groupby(['seed','arm','step'])[v].mean().unstack('arm')
        change=by.N-by.A
        diffs[v+'_last']=change.xs(160,level='step')
        diffs[v+'_average']=change.groupby(level='seed').mean()
    family('followup','dynamic',diffs,False)
    print(out[['negative_fraction','mean_cos','descent_cos','total_dot','oracle_accuracy']])
if __name__=='__main__':
    run()
