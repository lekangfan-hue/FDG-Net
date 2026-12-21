"""Independent post-freeze audit. Never supplies input to a training or evaluation job."""
from experiments.rev9.base import *
from experiments.rev9.forecast import pgroup
from scipy.spatial.distance import squareform, pdist
from itertools import combinations

def check_close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-10,rtol=1e-10)

def ustat(k,groups):
    d=np.zeros((len(groups),len(groups)))
    intra=[k[np.ix_(v,v)].sum()/(len(v)*(len(v)-1)) for v in groups]
    for i,j in combinations(range(len(groups)),2):
        d[i,j]=d[j,i]=2*k[np.ix_(groups[i],groups[j])].mean()-intra[i]-intra[j]
    return d

def direct(ref,dist):
    anchor=[]
    for i in range(len(ref)):
        scores=[]
        for j,k in combinations(sorted(set(range(len(ref)))-{i}),2):
            diff=ref[i,j]-ref[i,k]
            if abs(diff)<=1.e-12:continue
            pred=dist[:,i,j]-dist[:,i,k]
            scores.append(np.where(abs(pred)<=1.e-12,.5,(diff*pred>0).astype(float)))
        if scores:anchor.append(np.mean(scores,axis=0))
    return np.mean(anchor,axis=0)

def check_geometry(n,table):
    base=root()/'G'/n/'main'
    f=read(base/'km8.npz')
    raw=read(cache(n))
    x=raw['x']
    ids=f['ix']
    assert ids.min()>=int(.8*len(x)) and np.diff(ids).min()>=16
    assert ids.max()+16<=len(x)
    blocks=f['num']
    mask=f['mask']
    k=mask.shape[1]
    assert np.all(mask.sum((0,1))<=1)
    if k<4:
        assert table.estimate.isna().all()
        return dict(K=k)
    train=x[:int(len(x)*.3)]
    y=x[ids[:,None]+np.arange(8,16)]
    obs=(y-np.nanmean(train,axis=0))/np.nanstd(train,axis=0)
    kernel=squareform(pdist(transform_trajectories(obs,np.ones(4),TRAJECTORY)))
    check_close(kernel,f['kernel'])
    arms=['I','A','H','G','SSGE_S5']
    vectors={a:np.array([read(base/a/str(seed)/'out.npz')['z'][960:] for seed in SEEDS],float) for a in arms}
    def evaluate(reps,original=False):
        q,a,b=[[np.repeat(np.where(g)[0],reps[g]) for g in role] for role in mask]
        ra,rb=ustat(kernel,a),ustat(kernel,b)
        if original:
            check_close(ra,f['RefA'])
            check_close(rb,f['RefB'])
        scores=[]
        for arm in arms:
            z=vectors[arm]
            state=np.stack([z[:,i].mean(1) for i in q],1)
            ds=np.array([squareform(pdist(v)) for v in state])
            if original:check_close(ds,f[arm])
            scores.append(direct((ra+rb)/2,ds).mean())
        return scores[0]-np.array(scores[1:])
    effect=evaluate(np.ones(len(ids),int),True)
    ordered=table.set_index('contrast').loc[C['primary']]
    check_close(effect,ordered.estimate)
    w=f['weights'].astype(int)
    assert len(w)==10000
    ok=np.ones(len(w),bool)
    for j,role in enumerate(mask):
        for g in role:
            ok &= w[:,blocks[g]//3].sum(1)>int(j>0)
    np.testing.assert_array_equal(ok,np.isfinite(f['bootstrap']).all(1))
    for pos in np.linspace(0,ok.sum()-1,10,dtype=int):
        idx=np.where(ok)[0][pos]
        check_close(evaluate(w[idx,blocks//3]),f['bootstrap'][idx,:4])
    trials=f['bootstrap'][ok,:4]
    check_close(np.percentile(trials,[2.5,97.5],axis=0),ordered[['low','high']].to_numpy().T)
    p=(1+(abs(trials-effect)>=abs(effect)).sum(0))/(1+len(trials))
    check_close(p,ordered.p)
    return dict(K=k,valid=int(ok.sum()),expanded_samples=10)

def audit():
    frame=pd.read_csv(O/'contrasts.csv',float_precision='round_trip')
    p=frame.p.fillna(1).to_numpy()
    order=p.argsort()
    check_close(np.minimum(1,np.maximum.accumulate(p[order]*np.arange(36,0,-1))),frame.holm.to_numpy()[order])
    summary={}
    for n in NAMES:
        summary[n]=check_geometry(n,frame[frame.dataset==n])
        data=read(cache(n,'all'))
        t=data['bounds'][1]
        assert np.nanstd(data['x'][:t].astype(float),0).min()>0
        groups=groupcols(data['x'].shape[1])
        for cols in groups:
            sub=pgroup(data,cols)
            assert len(sub['x'])==t and sub['cuts'][-1]==t
            assert np.nanstd(sub['x'][:sub['cuts'][1]],0).min()>0,(n,cols)
            for j in range(5):
                assert sub[f'past{j}'].max()+16<=sub[f'train{j}'].min()
                assert sub[f'train{j}'].max()+16<=t
        summary[n]['P_groups']=len(groups)
        print(n,summary[n],flush=True)
    hashes=list((root()/'G').glob('*/*/*/*/model.pt'))+list((root()/'scale').glob('*/*/*/model.pt'))
    assert len(hashes)==546
    for f in hashes:
        h=hashlib.sha256()
        for key,v in torch.load(f,map_location='cpu',weights_only=True).items():
            h.update(key.encode())
            h.update(v.contiguous().numpy().tobytes())
        assert h.hexdigest()==json.loads(f.with_name('done.json').read_text())['final']
    init={}
    starts=0
    paths=sorted((root()/'P').glob('*/*/*/*/done.json'))
    last=None
    for f in paths:
        rec=verify(f)
        n,h,s=rec['dataset'],rec['horizon'],rec['seed']
        if n!=last:
            data=read(cache(n,'all'))
            last=n
        assert init.setdefault((n,h,s),rec['init'])==rec['init']
        values=read(f.with_name('origins.npz'))
        t=values['origin']
        np.testing.assert_array_equal(t,data['test'+str(h)]+96)
        assert t.min()>=data['bounds'][2] and t.max()+h<=data['bounds'][3]
        assert len(t)==rec['origins']
        starts+=len(t)
        for field in ['mse','mae']:
            assert np.isfinite(values[field]).all()
            np.testing.assert_allclose(values[field].mean(),rec[field],rtol=2e-6)
    record=dict(protocol=lock()['hash'],timestamp=time.strftime('%F %T %z'),G_model_hashes=len(hashes),
                datasets=summary,P_jobs=len(paths),P_origins=starts,holm=36)
    dump(O/'independent_audit.json',record)
    print(record)

if __name__=='__main__':audit()
