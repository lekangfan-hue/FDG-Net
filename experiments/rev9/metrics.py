from .training import *
from scipy.spatial.distance import cdist,squareform
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
EPS=1e-12

def state_map(data,part,kind):
    cut=data['cuts'][1]
    ix=valid_starts(data['x'],0,cut,8)
    test=data[part+'8']
    mu,sd,*_=train_arrays(data)
    X=sliding_window_view(data['x'],8,axis=0).transpose(0,2,1)
    z=((X[np.r_[ix,test]]-mu)/sd).reshape(len(ix)+len(test),32)
    if kind=='km':
        fit=KMeans(n_clusters=8,random_state=1701,n_init=20).fit(z[:len(ix)])
        cent=fit.cluster_centers_
        ids=np.lexsort(cent[:,::-1].T)
        s=np.argsort(ids)[fit.predict(z)]
        param=cent[ids]
    else:
        fit=PCA(1,svd_solver='full').fit(z[:len(ix)])
        pc=fit.transform(z).ravel()
        bounds=np.quantile(pc[:len(ix)],np.arange(1,8)/8)
        s=np.searchsorted(bounds,pc)
        param=np.r_[fit.mean_,fit.components_[0],bounds]
    return s[:len(ix)],s[len(ix):],param

def windows(data,part):
    mu,sd,*_=train_arrays(data)
    y=sliding_window_view(data['x'],8,axis=0).transpose(0,2,1)[data[part+'8']+8]
    return (y-mu)/sd
def kernel(y):
    v=transform_trajectories(y,np.ones(4),TRAJECTORY).astype(float)
    return cdist(v,v)
def energy(sums,counts):
    # signed off-diagonal U estimates. D_ii in the observation kernel is zero.
    diag=np.diagonal(sums,axis1=-2,axis2=-1)/(counts*(counts-1))
    out=2*sums/(counts[...,None]*counts[...,None,:])-diag[...,None]-diag[...,None,:]
    i=np.arange(out.shape[-1])
    out[...,i,i]=0.
    return out
def reference(dist,masks):
    w=masks.astype(float)
    return energy(w@dist@w.T,w.sum(1))

def triples(k):
    return np.array([(i,j,l) for i in range(k) for j,l in itertools.combinations(range(k),2) if i!=j and i!=l]).T
def gap(d):
    i,j,k=triples(d.shape[-1])
    return d[...,i,k]-d[...,i,j]
def sign(x):
    return np.where(abs(x)<=EPS,0,np.sign(x))
def rga(ref,pred):
    y=sign(gap(ref))
    p=sign(gap(pred))
    n=ref.shape[-1]
    score=(1+p*y)/2
    valid=(y!=0)
    numerator=(score*valid).reshape(*score.shape[:-1],n,-1).sum(-1)
    denom=valid.reshape(*y.shape[:-1],n,-1).sum(-1)
    return np.divide(numerator,denom,out=np.zeros_like(numerator),where=denom>0).sum(-1)/np.maximum(1,(denom>0).sum(-1))

def flat(x):
    return x[np.triu_indices(len(x),1)]
def recall(d,p,k):
    order=lambda a:np.argsort(np.where(np.eye(len(a)),np.inf,a),axis=1,kind='stable')[:,:k]
    return np.mean([(len(set(i)&set(j)))/k for i,j in zip(order(d),order(p))])
def rho(a,b):
    return float(spearmanr(flat(a),flat(b)).statistic) if np.ptp(flat(a)) and np.ptp(flat(b)) else np.nan
def metrics(ref,p):
    nbr=np.argmin(np.where(np.eye(len(p)),np.inf,p),1)
    return dict(RGA=float(rga(ref,p)),spearman=rho(ref,p),recall1=recall(ref,p,1),recall2=recall(ref,p,2),
        regret=float(np.mean(ref[np.arange(len(p)),nbr]-np.min(np.where(np.eye(len(p)),np.inf,ref),1))))
def bins(d):
    k=len(d)
    v=abs(gap(d)).reshape(k,-1)
    rank=np.argsort(np.argsort(v,axis=1,kind='stable'),axis=1)
    return (rank*4//v.shape[1]).ravel()
def margin_values(by,truth,p):
    b=bins(by)
    y=sign(gap(truth))
    acc=(1+y*sign(gap(p)))/2
    for q in range(4):
        take=(b==q)&(y!=0)
        yield q,int(take.sum()),acc[...,take].mean(-1) if take.any() else np.nan

def support(data,part,kind,block):
    train,s,param=state_map(data,part,kind)
    numbers=data[part+str(block)+'num']
    role=numbers%3
    states=np.arange(8)
    masks=(states[None,:,None]==s)&(np.arange(3)[:,None,None]==role)
    counts=masks.sum(-1)
    blocks=np.array([[np.unique(numbers[ix]).size for ix in g] for g in masks])
    ok=np.all(counts>=8,axis=0)
    cov=float(ok[s].mean())
    info=dict(K=int(ok.sum()),states=','.join(map(str,states[ok])),coverage=cov,
            min_blocks=int(blocks[:,ok].min()) if ok.any() else 0,
            counts=json.dumps(counts.tolist()),blocks=json.dumps(blocks.tolist()),
            cycles=int((numbers.max()+1)//3),windows=len(s),
            adjacent_same=float(np.mean(s[1:][np.diff(numbers)==1]==s[:-1][np.diff(numbers)==1])),
            drift=float(.5*np.abs(np.bincount(s,minlength=8)/len(s)-np.bincount(train,minlength=8)/len(train)).sum()),
            prior=json.dumps((np.bincount(train,minlength=8)/len(train)).tolist()),
            current=json.dumps((np.bincount(s,minlength=8)/len(s)).tolist()))
    return s,param,numbers,masks[:,ok],info
def geometry_arrays(data,part,kind,block):
    s,param,num,mask,info=support(data,part,kind,block)
    info.update(stable=False,eligible=False,reason='K<4')
    if info['K']<4:
        return info,mask,None,None,num,s,param
    y=windows(data,part)
    dist=kernel(y)
    A,B=[reference(dist,g) for g in mask[1:]]
    ref=(A+B)/2
    p=rho(A,B)
    acc=(rga(A,B)+rga(B,A))/2
    stable=bool(p>=.70 and acc>=.80)
    reason=[]
    if info['coverage']<.6:reason.append('coverage')
    if info['min_blocks']<3:reason.append('blocks')
    if not stable:reason.append('AB unstable')
    info.update(rho=p,agreement=acc,nbr1=recall(A,B,1),nbr2=recall(A,B,2),
        negativeA=np.mean(flat(A)<0),negativeB=np.mean(flat(B)<0),negative=np.mean(flat(ref)<0),
        ties=int((sign(gap(ref))==0).sum()),triplets=len(gap(ref)),stable=stable,
        eligible=not reason,reason=','.join(reason) or 'pass')
    return info,mask,dist,(ref,A,B),num,s,param

def subsample(dist,mask,other,r,rg):
    # Draw independently for each state, without replacement inside a draw.
    ids=np.stack([rg.choice(np.flatnonzero(v),size=r,replace=False) for v in mask])
    sums=dist[ids[:,None,:,None],ids[None,:,None,:]].sum((-2,-1))
    return energy(sums,np.full(len(ids),r))
def budgets(n,dist,mask,refs):
    rows=[]
    rg=np.random.default_rng(C['seed_sampling'])
    sizes=mask[1:].sum(-1).min(0)
    common=sizes>=32
    for r in C['R']:
        for group,keep in [('available',sizes>=r),('common32',common)]:
            base=dict(dataset=n,R=r,subset=group,K=int(keep.sum()),coverage=mask[:,keep].sum()/mask.shape[-1])
            if keep.sum()<4:
                rows.append(dict(**base,status='NA',reason='K<4 at requested R'))
                continue
            for direction in (1,2):
                truth=refs[3-direction][np.ix_(keep,keep)]
                draws=np.stack([subsample(dist,mask[direction,keep],truth,r,rg) for _ in range(200)])
                q=np.triu_indices(len(truth),1)
                diffs=np.abs(draws-truth)[:,q[0],q[1]].mean(1)
                disagree=1-rga(truth,draws)
                b=bins(truth)
                score=(1-sign(gap(truth))*sign(gap(draws)))/2
                for i in range(200):
                    row=dict(**base,status='OK',direction=direction,draw=i,mae=diffs[i],disagreement=disagree[i])
                    for j in range(4):
                        take=(b==j)&(sign(gap(truth))!=0)
                        row['q'+str(j)]=score[i,take].mean() if take.any() else np.nan
                    rows.append(row)
    return rows
def pred_matrix(z,query):
    return squareform(pdist(query.astype(float)@z/query.sum(1)[:,None]))
def neighbors(distance,origins,k=32):
    ordered=np.argsort(distance,kind='stable')
    valid=np.ones(len(origins),bool)
    chosen=[]
    for j in ordered:
        if valid[j]:
            chosen.append(j)
            if len(chosen)==k:return chosen
            valid&=abs(origins-origins[j])>=8
    raise ValueError('insufficient independent candidate windows')
def local(n,data,part,z):
    *_,v,orig=train_arrays(data)
    truth=windows(data,part)
    q=np.flatnonzero((data[part+'8num']%3)==0)
    out=[]
    for a,arr in z.items():
        for seed,mat in zip(SEEDS if a in ARMS else [0],arr):
            distances=cdist(mat[960:][q],mat[:960])
            ix=np.stack([neighbors(d,orig) for d in distances])
            assert (np.diff(np.sort(orig[ix],axis=1),axis=1)>=8).all()
            m=score(v[orig[ix],8:],truth[q])
            out.append(pd.DataFrame(dict(dataset=n,arm=a,seed=seed,origin=data[part+'8'][q],
              es=m['es'],crps=m['crps'],neighbors=[' '.join(map(str,row)) for row in orig[ix]])))
    return pd.concat(out)
