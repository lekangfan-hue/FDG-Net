"""Intervene on the squared Energy metric only, leaving all rankings fixed."""
import sys
from .common import *

def normalize_weight(pairs,var,kind):
    assert pairs.shape==(120,28) and var.shape==(120,168)
    assert np.isfinite(pairs).all() and np.isfinite(var).all() and var.min()>=0
    if kind=='S4':
        rms2=np.repeat(np.mean(pairs.reshape(5,-1)**2,axis=1),24)
    elif kind=='S5':
        rms2=np.mean(pairs**2,axis=1)
    else:
        rms2=np.ones(120)
    good=rms2>0
    w=np.ones_like(var,dtype=float)
    if good.any():
        v=var[good]/rms2[good,None]
        c=np.median(v)
        if c>0:
            w[good]=c/(c+v)
    return w

def weights(d):
    var,p=d['variance'][:120],d['pairs'][:120]
    w={k:normalize_weight(p,var,k) for k in ['S0','S4','S5']}
    w['S6']=np.ones_like(var)
    for k,coefs in PLAN['factors'].items():
        a=np.repeat(coefs,24).astype(float)[:,None]
        w[k]=normalize_weight(p*a,var*a**2,k)
    return w

def audit(s,d,ref):
    w=weights(d)
    np.testing.assert_array_equal(w['S0'],d['w'][:120])
    np.testing.assert_array_equal(w['S0'],w['S1'])
    rows=[]
    for label,coefs in PLAN['factors'].items():
        a=np.repeat(coefs,24).astype(float)[:,None]
        for key in ['U','V']:
            u=d[key][:120]*a[:,:,None,None]
            g=u[...,K]-u[...,J]
            y=np.sign(g.mean((1,2)))
            np.testing.assert_array_equal(y,d['y' if key=='U' else 'vy'][:120])
            if key=='V':
                continue
            v=g.mean(2).var(1,ddof=1)/B
            m=g.mean((1,2))
            np.testing.assert_allclose(v,d['variance'][:120]*a**2,rtol=1e-10)
            np.testing.assert_allclose(m,d['mean'][:120]*a,atol=1e-11)
            assert v.min()>0
            zerr=np.abs(np.abs(m)/np.sqrt(v)-d['z'][:120]).max()
            assert zerr<1e-8
            sq=ref['reference_distance'][:120]**2*a
            truth=np.sign(sq[:,K]-sq[:,J])
            np.testing.assert_array_equal(truth,np.sign(ref['oracle_gap'][:120]))
            miss=truth!=y
            np.testing.assert_array_equal(miss,np.sign(ref['oracle_gap'][:120])!=d['y'][:120])
        p=d['pairs'][:120]*a
        for k in ['S4','S5']:
            np.testing.assert_allclose(normalize_weight(p,d['variance'][:120]*a**2,k),w[k],rtol=1e-12)
        if label in ['S2','S3']:
            assert not np.array_equal(w[label],w['S0'])
        rows.append(dict(seed=s,arm=label,teacher_errors=miss.sum(),max_z_error=zerr,
                         max_weight_change=np.max(abs(w[label]-w['S0'])),direction_changes=0))
    a=np.linspace(.2,3,120)[:,None]
    np.testing.assert_allclose(normalize_weight(d['pairs'][:120]*a,d['variance'][:120]*a**2,'S5'),w['S5'])
    write_csv(work(s)/'invariants.csv',pd.DataFrame(rows))

def location(s,k):
    name='M2' if k=='S6' else 'M8'
    base=source(s)/'A32_32' if s in SEEDS and k in ['S0','S6'] else work(s)/k
    return base,name

def fit_scale(s,x,d,dev):
    assert (work(s)/'invariants.csv').is_file()
    for k,w in weights(d).items():
        if k=='S1':
            continue
        base,method=location(s,k)
        data=dict(d,w=d['w'].copy())
        data['w'][:120]=w
        for model in PLAN['models']:
            if base.is_relative_to(RAW):
                one(base,x,data,method,model,dev)
            verify(base/f'{method}_{model}.json')
    print(s,'scale complete',time.strftime('%T'),flush=True)
if __name__=='__main__':
    for s in SEEDS:
        x,d,r=load(s)
        work(s).mkdir(parents=True,exist_ok=True)
        audit(s,d,r)
        print(s,'invariants passed',flush=True)
