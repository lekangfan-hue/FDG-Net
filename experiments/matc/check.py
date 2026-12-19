"""Independent reconstruction from double precision distances, integer wins and raw schedules."""
import sys
from scipy.spatial.distance import pdist
from experiments.rag_net_variance_attribution.crosscheck import exact_probability
from .evaluate import arms
from .train import batch_weights,reverse_map
from .common import *

def verify_order(s,ctx,d,r):
    assert np.array_equal(ctx['keys'][:,2].astype(int),r['data_seed'])
    assert np.array_equal(ctx['keys'][:,2].astype(int)//100,np.full(145,s))
    assert r['reference_passed'].all()
    assert (r['stable'].sum(1)>0).all()
    np.testing.assert_allclose(ctx['x_mean'],ctx['raw_x'][:120].mean((0,1,2)),rtol=1e-6)
    np.testing.assert_allclose(ctx['x_std'],ctx['raw_x'][:120].std((0,1,2)),rtol=1e-6)
    b=d['U'][:120].mean(2)
    v=(b[:,:,K]-b[:,:,J]).var(1,ddof=1)/24
    np.testing.assert_allclose(d['variance'][:120],v,rtol=1e-9)
    w=d['w'][:120]
    np.testing.assert_allclose(w,np.median(v)/(np.median(v)+v),rtol=1e-9)
    rev=reverse_map(w)
    for m in PLAN['models']:
        order=balance(m)
        assert (np.bincount(order.ravel())==20).all()
        for ix in order:
            batch=torch.tensor(w[ix,None],dtype=torch.float32)
            group=batch_weights(batch,'B',rev)
            assert torch.equal(group,batch_weights(batch,'D',rev))
            opposite=batch_weights(batch,'F',rev)
            torch.testing.assert_close(group.reshape(5,-1)[rev],opposite.reshape(5,-1))
    return rev

def recover(s):
    x,d,r=load(s)
    rev=verify_order(s,x,d,r)
    i,j,k=r['triplets']
    test=np.arange(125,145)
    truth=np.sign(r['oracle_gap'][test])
    rows=[]
    for model in PLAN['models']:
        for a,base,idx in arms(s):
            loc=str(base)+'_'+str(model)
            info=verify(Path(loc+'.json'))
            series=read(loc+'.npz')
            state=torch.load(loc+'.pt',map_location='cpu',weights_only=True)
            h=hashlib.sha256()
            for name,value in state.items():
                h.update(name.encode())
                h.update(value.detach().contiguous().numpy().tobytes())
            assert h.hexdigest()==info['final_state']
            order=series['order']
            if idx is not None:
                np.testing.assert_array_equal(order,balance(model)[:,3*idx:3*idx+3])
            if s in SEEDS and a in ['A','N']:
                name='A' if a=='A' else 'D'
                old=verify(source(s)/'A32_32'/f'{name}_{model}.json')
                assert info['final_state']==old['final_state']
            assert order.max()<120 and np.isfinite(series['loss']).all()
            for f in (range(5) if idx is None else [idx]):
                q=slice(4*f,4*f+4)
                pts=series['z'][test[q]].astype(float)
                # Direct triplet differences, independent of the upper triangle index map.
                dist=lambda v:np.linalg.norm(pts[:,i]-pts[:,v],axis=-1)
                wins=1+truth[q]*np.sign(dist(k)-dist(j))
                mask=r['stable'][test[q]]
                rows.append(dict(seed=s,model=model,arm=a,mechanism=F[f],hits2=int(wins.sum()),
                        accuracy=wins.mean()/2,stable_acc=((wins*mask).sum(1)/mask.sum(1)).mean()/2))
    return rows,dict(seed=s,train_stable=int(r['stable'][:120].sum()),test_stable=int(r['stable'][125:].sum()),
                     reverse=' '.join(F[i] for i in rev),converged=float(d['residual'].max()))

def run(stage):
    rows=[]
    summaries=[]
    hashes=set()
    for s in [*SEEDS,*NEW]:
        ctx=read(source(s)/'context.npz')
        for h in ctx['raw_x'].reshape(-1,8,4):
            key=pack(h)
            assert key not in hashes
            hashes.add(key)
    assert len(hashes)==69600
    for s in SEEDS if stage=='followup' else NEW:
        block,summary=recover(s)
        rows.extend(block)
        summaries.append(summary)
    df=pd.DataFrame(rows)
    write_csv(OUT/(stage+'_integer_scores.csv'),df)
    write_csv(OUT/(stage+'_audit.csv'),pd.DataFrame(summaries))
    keys=['seed','model','arm','mechanism']
    x=df.set_index(keys).sort_index()
    y=pd.read_csv(OUT/f'{stage}_scores.csv').query("split=='test'").set_index(keys).sort_index()
    assert x.index.equals(y.index)
    err=(x[['accuracy','stable_acc']]-y[['accuracy','stable_acc']]).abs().max().max()
    assert err<1e-13
    # Count the number of sign assignments reaching each exact integer boundary.
    stats=['scale','factorial','factorial_masked','gmm'] if stage=='followup' else ['primary']
    checks=[]
    for st in stats:
        for row in pd.read_csv(OUT/f'{stage}_{st}_stats.csv').itertuples():
            name=row.contrast
            is_gmm=st=='gmm' or name=='G2-C_gmm'
            part=df[df.mechanism==F[1]] if is_gmm else df
            t=part.groupby(['seed','arm']).hits2.sum().unstack()
            def get(k):
                return t[k.replace('_gmm','')+('m' if st=='factorial_masked' else '')].astype(int)
            if name=='interaction':
                v=get('D')-get('C')-get('B')+get('A')
            else:
                left,right=name.split('-')
                v=get(left)-get(right)
            delta=v.mean()/(2688 if is_gmm else 13440)
            p=exact_probability(v.tolist())
            assert abs(delta-row.mean)<1e-13 and abs(p-row.p)<1e-13
            checks.append(dict(family=st,contrast=name,mean=delta,p=p))
    summary=dict(unique_histories=len(hashes),score_rows=len(x),max_abs_error=err,integer_checks=checks)
    write_json(OUT/f'{stage}_audit.json',summary)
    print(stage,len(checks),'exact p-values,',len(x),'score rows, maximum error',err,flush=True)
if __name__=='__main__':
    run('confirmation' if 'confirm' in sys.argv else 'followup')
