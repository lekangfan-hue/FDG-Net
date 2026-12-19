"""Independently reconstruct endpoint probe gradients and the first AdamW increment."""
from .train import *
from .common import *

def inspect(s,model,arm,x,c,d,r,dev):
    path=work(s)/'fit'/f'{arm}_{model}'
    verify(path.with_suffix('.json'))
    v=read(path.with_suffix('.vectors.npz'))
    net=fresh(x,c,model)
    idx=torch.tensor(balance(model)[0],device=dev)
    q=torch.tensor(Q,device=dev)
    label=d['y'] if arm in ['A','N'] else np.sign(r['oracle_gap'])
    y=torch.as_tensor(label,dtype=torch.float32,device=dev)[idx]
    native=torch.as_tensor(d['w'],dtype=torch.float32,device=dev)[idx]
    weights=torch.ones_like(native)
    if arm=='N':
        weights=native
    if arm=='D':
        weights=native.reshape(5,-1).mean(1).repeat_interleave(504).reshape(15,168)
    opt=torch.optim.AdamW(net.parameters(),**H['optimizer'])
    start=flat(net.parameters())
    z=embeddings(net,x[idx],c[idx])
    score=predicted_gaps(z,q)
    loss=(fn.softplus(-y*score/H['temperature'])*weights).sum()/weights.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    delta=(flat(net.parameters())-start).cpu().numpy()
    np.testing.assert_allclose(delta,v['delta'][0],atol=1e-7,rtol=1e-6)
    net.load_state_dict(torch.load(path.with_suffix('.pt'),map_location=dev,weights_only=True))
    net.eval()
    score=predicted_gaps(embeddings(net,x[idx],c[idx]),q)
    local=fn.softplus(-score*y/H['temperature'])*weights
    g=[]
    for i in range(5):
        sl=slice(i*3,i*3+3)
        grad=torch.autograd.grad(local[sl].sum()/weights[sl].sum(),tuple(net.parameters()),retain_graph=i!=4)
        g.append(flat(grad).cpu().numpy())
    np.testing.assert_allclose(g,v['grad'][-1],atol=1e-6,rtol=1e-5)
    return dict(seed=s,model=model,arm=arm,max_delta_error=np.abs(delta-v['delta'][0]).max(),
          max_gradient_error=np.abs(g-v['grad'][-1]).max())

def run(seeds):
    dev=device()
    rows=[]
    for s in seeds:
        ctx,d,r=load(s)
        x,c=[torch.as_tensor(ctx[k],dtype=torch.float32,device=dev) for k in ('x','c')]
        for m in PLAN['models']:
            for k in ('A','N','C','D'):
                rows.append(inspect(s,m,k,x,c,d,r,dev))
    data=pd.DataFrame(rows)
    print(len(data),data[['max_delta_error','max_gradient_error']].max())
    if seeds==SEEDS:
        write_csv(OUT/'gradient_checks.csv',data)
if __name__=='__main__':
    import sys
    run([1501] if 'probe' in sys.argv else SEEDS)
