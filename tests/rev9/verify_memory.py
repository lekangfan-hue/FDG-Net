"""Equivalence test on real train windows only. No test metrics or optimization choices."""
from scripts.rev9.memory import apply_memory_policy
from experiments.rev9.forecast import *
def run(h,data,x,stamp,remat,arm):
    model,cfg=backbone('Traffic',h,SEEDS[0],x.device)
    u,y,mark=batch(x,stamp,torch.tensor(data['train'+str(h)][:2],device=x.device),h)
    if remat:apply_memory_policy(model)
    if arm=='P2':
        model=Extended(model,x.shape[1],h).to(x.device)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr'])
    model.train()
    torch.manual_seed(SEEDS[0])
    if arm=='P2':
        z=u[:,-8:,:4].reshape(2,1,32).expand(-1,len(groupcols(x.shape[1])),-1)
        pred=model(u,mark,z)
    else:pred=model(u,mark,None,None)
    cost=objective(arm,pred,y,u,cfg)
    cost.backward()
    grads=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.grad is not None:
            grads.update(name.encode())
            grads.update(p.grad.cpu().numpy().tobytes())
    opt.step()
    return dict(outputs=pack(pred.detach().cpu().numpy()),loss=cost.item(),gradients=grads.hexdigest(),
                state=state_digest(model),rng=pack(torch.cuda.get_rng_state().numpy()))

if __name__=='__main__':
    dev=env()
    data,x,stamp=dataset('Traffic',96,dev)
    results=[]
    for h in horizons('Traffic'):
        for arm in ['DF','DistDF','P2']:
            a=run(h,data,x,stamp,False,arm)
            b=run(h,data,x,stamp,True,arm)
            assert a==b,(h,arm,a,b)
            results.append(dict(horizon=h,arm=arm,equal=True,**a))
            print(h,arm,'matched',flush=True)
    csv(O/'Traffic_memory_equivalence.csv',results)
