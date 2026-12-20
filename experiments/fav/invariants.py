"""Audit fixed inputs and the actual differentiated network in double precision."""
from .run import *

def diff(x,y):
    return float(np.max(np.abs(x-y)))

def check(s):
    d=pool(s,'center')
    ctx=context(s)
    ref=read(folder(s)/'oracle.npz')
    p,v,y,g=[d[k][:120] for k in ['pairs','variance','y','mean']]
    truth=ref['oracle_gap'][:120]
    assert (y!=0).all() and np.array_equal(np.sign(g),y)
    baseline=terms(p,v,y!=0)
    records=[]
    for seed in PLAN['models']:
        order=schedule(seed,5)
        ix=order[0]
        x,c,h=[torch.tensor(ctx[k][ix],dtype=torch.double) for k in ['x','c','stats']]
        for arm in 'BEGI':
            net=initialize(kind(arm),seed,torch.device('cpu')).double().eval()
            z=encode(net,x,c,h)
            for scale in SCALES:
                a=factors(scale)[:,None]
                pp,vv=a*p,a**2*v
                assert np.array_equal(np.sign(g*a),y)
                assert np.array_equal(np.sign(truth*a),np.sign(truth))
                np.testing.assert_allclose(pp[:,K]-pp[:,J],g*a,atol=1e-10,rtol=1e-11)
                tt=terms(pp,vv,y!=0)
                np.testing.assert_allclose(tt[0],baseline[0]*a[:,0]**2,atol=1e-12,rtol=1e-12)
                np.testing.assert_allclose(tt[1],baseline[1],atol=1e-12,rtol=1e-12)
                lab,w=inputs(arm,d,order,scale)
                assert np.array_equal(y,lab)
                l=loss(z,torch.tensor(Q),torch.tensor(y[ix]),torch.tensor(w[0]))
                grad=torch.cat([t.reshape(-1) for t in torch.autograd.grad(l,net.parameters(),retain_graph=True)]).numpy()
                cur=terms(pp,vv,y!=0,arm in 'GI')
                mass=w.sum(2)
                val=float(l.detach())
                if scale=='S0':
                    w0,m0,l0,g0,u0,r0=w,mass,val,grad,cur[3],cur[4]
                changes=dict(coef_delta=diff(w0,w),panel_delta=diff(mass,m0),loss_delta=abs(l0-val),
                             grad_delta=diff(grad,g0),u_delta=diff(cur[3],u0),m_delta=diff(cur[4],r0))
                if arm in 'GI' or scale=='I0':
                    assert max(changes.values())<1e-10,(s,seed,arm,scale,changes)
                contrib=dict(zip(F,w.reshape(160,5,-1).sum(2).mean(0)))
                records.append(dict(seed=s,model=seed,arm=arm,scale=scale,**changes,loss=val,
                    teacher_errors=int((np.sign(truth*a)!=np.sign(g*a)).sum()),
                    v_delta=diff(tt[1],baseline[1]),**contrib))
    return records

if __name__=='__main__':
    torch.set_num_threads(1)
    rows=[]
    for s in SEEDS:
        for _ in range(600):
            if (folder(s)/'center.json').exists():
                break
            time.sleep(3)
        rows.extend(check(s))
        print(s,'checked',flush=True)
    write_csv(OUT/'invariants.csv',pd.DataFrame(rows))
