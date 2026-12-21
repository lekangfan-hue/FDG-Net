"""All-task P training-only compatibility audit. No optimization or model selection."""
from experiments.rev9.forecast import *
from scripts.rev9.memory import apply_memory_policy
def check_batch(data,x,stamp,n,h,dev):
    model,cfg=backbone(n,h,SEEDS[0],dev)
    if n=="Traffic":apply_memory_policy(model)
    bs=cfg['batch_size']
    u,y,mark=batch(x,stamp,torch.tensor(data['train'+str(h)][:bs],device=dev),h)
    assert len(u)==bs and torch.isfinite(u).all()
    model.train()
    torch.cuda.reset_peak_memory_stats()
    pred=model(u,mark,None,None)
    assert pred.shape==y.shape and torch.isfinite(pred).all()
    loss=objective('DistDF',pred,y,u,cfg)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    m1=torch.cuda.max_memory_allocated()
    model.zero_grad(set_to_none=True)
    del pred,loss
    torch.cuda.reset_peak_memory_stats()
    ext=Extended(model,x.shape[1],h).to(dev)
    # Only the tensor contract and zero initialization are tested here.
    z=u[:,-8:,groupcols(x.shape[1])[0]].reshape(bs,1,32).expand(-1,len(groupcols(x.shape[1])),-1)
    ext.eval()
    with torch.no_grad():torch.testing.assert_close(ext(u,mark,z),model(u,mark,None,None))
    ext.train()
    v=ext(u,mark,z)
    (v-y).square().mean().backward()
    assert torch.isfinite(ext.w.grad).all() and ext.w.grad.abs().sum()>0
    m2=torch.cuda.max_memory_allocated()
    return dict(dataset=n,horizon=h,batch=bs,P1_peak_MiB=m1/2**20,P2_head_peak_MiB=m2/2**20)
if __name__=='__main__':
    dev=env()
    torch.cuda.set_per_process_memory_fraction(.58)
    rows=[]
    for n in NAMES:
        data,x,stamp=dataset(n,horizons(n)[0],dev)
        for h in horizons(n):
            res=check_batch(data,x,stamp,n,h,dev)
            print(res,flush=True)
            rows.append(res)
            torch.cuda.empty_cache()
    csv(O/'P_training_batch_check.csv',rows)
