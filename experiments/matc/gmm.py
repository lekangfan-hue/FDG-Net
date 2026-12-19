"""G0. Compute a component quadratic form independently of the pairwise Oracle."""
from scipy.integrate import quad_vec
from scipy.special import softmax
from experiments.v2_3_finite_sample_geometry.oracle import TRAJECTORY,transform_trajectories,build
from .common import *

def posterior(o,x):
    x=x.astype(np.float64)
    past=x[:,:-1]
    future=x[:,1:]
    e=lambda a:a.sum((1,2))[:,None]
    phi=np.asarray(o.spec.history_phis)[None]
    sig=1-phi**2
    logp=-(e(future**2)-2*phi*e(past*future)+phi**2*e(past**2))/(2*sig)
    logp-=past[0].size*.5*np.log(sig)
    return softmax(logp+np.log(o.prior),axis=1)

def components(o,scale):
    # Use the same rounded linear trajectory map, but integrate on its rank-32 range.
    psi=transform_trajectories(np.eye(o.TD).reshape(-1,o.T,o.D),scale,TRAJECTORY).T.astype(float)
    basis,sv,_=np.linalg.svd(np.sqrt(2)*psi@o.three_mode_chol,full_matrices=False)
    means=np.stack(o.three_mode_centers)@psi.T@basis
    shift=(means[:,None,:]-means[None,:,:])**2
    def integrand(t):
        v=2*sv**2*t*t
        log=-np.log1p(v).sum()/2-(shift/(1+v)).sum(-1)*t*t
        return -np.expm1(log)/(t*t*np.sqrt(np.pi))
    mat,err=quad_vec(integrand,0,np.inf,epsabs=1e-12,epsrel=1e-12)
    assert err<1e-9
    return mat,err

def compare(x,r):
    o=build('gaussian_mixture',4,OLD)
    mat,err=components(o,x['scale'])
    ix=np.where(np.array(MECH)=='gaussian_mixture')[0]
    raw=x['raw_x'][ix].reshape(-1,o.H,o.D)
    assert (x['raw_c'][ix]==x['raw_c'][ix,:1]).all()
    pi=posterior(o,raw)
    np.testing.assert_allclose(pi,o.compute_posterior(raw),atol=1e-12)
    q=(pi@o.three_mode_weights).reshape(-1,8,3)
    diff=q[:,I0]-q[:,I1]
    sq=-np.einsum('bik,kl,bil->bi',diff,mat,diff)
    np.testing.assert_allclose(sq,r['reference_distance'][ix]**2,atol=1e-8,rtol=0)
    center=np.eye(3)-np.ones((3,3))/3
    eig=np.linalg.eigvalsh(-center@mat@center)
    assert eig[0]>-1e-10 and eig[1]>0
    return ix,mat,err,pi.reshape(-1,8,3),q,sq,eig

def run(seeds):
    rows=[]
    for s in seeds:
        x,d,r=load(s)
        ix,mat,err,pi,q,sq,eig=compare(x,r)
        save(work(s)/'G0.npz',ix=ix,matrix=mat,posterior=pi,weights=q,squared=sq)
        gaps=sq[:,K]-sq[:,J]
        for j,i in enumerate(ix):
            gold=r['oracle_gap'][i]
            mism=np.sign(gaps[j])!=np.sign(gold)
            rows.append(dict(seed=s,panel=i,split='train' if i<120 else ('validation' if i<125 else 'test'),
              max_abs_error=np.abs(sq[j]-r['reference_distance'][i]**2).max(),
              mean_abs_error=np.abs(sq[j]-r['reference_distance'][i]**2).mean(),integration_error=err,
              mismatches=mism.sum(),max_mismatch=np.max(abs(gold[mism]),initial=0),
              min_margin=np.abs(gold).min(),accuracy=score_sign(np.sign(gold),np.sign(gaps[j])).mean(),
              teacher_accuracy=score_sign(np.sign(gold),d['y'][i]).mean(),eig1=eig[1],eig2=eig[2]))
    df=pd.DataFrame(rows)
    write_csv(OUT/f'g0_{seeds[0]}.csv',df)
    print(df.groupby('split').agg({'accuracy':'mean','teacher_accuracy':'mean','max_abs_error':'max',
        'mismatches':'sum','min_margin':'min','max_mismatch':'max'}).to_string())
if __name__=='__main__':
    import sys
    run(NEW if 'confirm' in sys.argv else SEEDS)
