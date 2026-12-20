"""One cached CUDA graph per fixed minibatch shape. No trained state is shared."""
import os,resource,time
import torch
from experiments.fsv.train import rnc,state_digest
from experiments.fsv.base import pack,save,seal,verify
from .method import *

class Step:
    def __init__(self,net,batch,q,graph,listwise):
        self.net=net
        self.q=q
        self.opt=torch.optim.AdamW(net.parameters(),**H['optimizer'],fused=graph,capturable=graph)
        self.listwise=listwise
        self.graph=None
        if graph:
            self.buffers=[v.clone() for v in batch]
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step(self.buffers)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.recorded=self.step(self.buffers)

    def step(self,batch):
        x,c,h,y,w=batch
        self.opt.zero_grad(set_to_none=True)
        z=encode(self.net,x,c,h)
        value=rnc(z,w) if self.listwise else loss(z,self.q,y,w)
        value.backward()
        self.opt.step()
        return value.detach()

    def reset(self,original,seed):
        self.net.load_state_dict(original.state_dict())
        self.net.train()
        for state in self.opt.state.values():
            for v in state.values():
                v.zero_()
        torch.manual_seed(seed)

    def __call__(self,batch):
        if self.graph is None:
            return self.step(batch)
        for dst,src in zip(self.buffers,batch):
            dst.copy_(src)
        self.graph.replay()
        return self.recorded

STEPS={}
def fit(arm,seed,ctx,cache,order,dev,scale='S0',eager=False):
    start=time.perf_counter()
    gpu=dev.type=='cuda'
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    def tensor(a):
        return torch.as_tensor(a,device=dev,dtype=torch.float32)
    x,c,h=map(tensor,[ctx['x'],ctx['c'],ctx['placebo' if arm=='J' else 'stats']])
    q=torch.as_tensor(Q,device=dev)
    y,w=inputs(arm,cache,order,scale)
    initial=initialize(kind(arm),seed,dev)
    init=state_digest(initial)
    idx=torch.as_tensor(order,device=dev)
    lists=arm=='L2'
    tensors=[a[idx] for a in (x,c,h,tensor(y))]
    tensors.append(tensor(w)[idx] if lists else tensor(w))
    graph=gpu and not lists and not eager
    key=(kind(arm),order.shape[1])
    setup=0.
    if graph:
        if key not in STEPS:
            before=time.perf_counter()
            import copy
            STEPS[key]=Step(copy.deepcopy(initial),[v[0] for v in tensors],q,True,False)
            torch.cuda.synchronize()
            setup=time.perf_counter()-before
        engine=STEPS[key]
    else:
        engine=Step(initial,None,q,False,lists)
    engine.reset(initial,seed)
    net=engine.net
    assert state_digest(net)==init
    history=torch.empty(len(order),device=dev)
    for t,batch in enumerate(zip(*tensors)):
        history[t]=engine(batch)
    values=history.cpu().numpy()
    assert len(values)==160 and np.isfinite(values).all()
    assert all(int(state['step'].item())==160 for state in engine.opt.state.values())
    end=time.perf_counter()
    net.eval()
    with torch.no_grad():
        z=encode(net,x,c,h).cpu().numpy()
    assert np.isfinite(z).all()
    meta=dict(arm=arm,model=seed,scale=scale,updates=len(values),parameters=sum(v.numel() for v in net.parameters()),
        initialization=init,final_state=state_digest(net),schedule=pack(order),train_seconds=end-start-setup,
        evaluation_seconds=time.perf_counter()-end,setup_seconds=setup,backend='cuda_graph' if graph else 'eager',
        gpu_mb=torch.cuda.max_memory_allocated()/2**20 if gpu else 0,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return net,z,values,meta

def checkpoint(dest,arm,seed,ctx,d,order,dev,scale='S0'):
    receipt=dest/'complete.json'
    if receipt.exists():
        rec=verify(receipt)
        assert rec['arm']==arm and rec['model']==seed and rec['scale']==scale and rec['schedule']==pack(order)
        return
    net,z,history,rec=fit(arm,seed,ctx,d,order,dev,scale)
    pred=dest/'outputs.npz'
    save(pred,z=z,loss=history,order=order)
    path=dest/'model.pt'
    torch.save(net.state_dict(),str(path)+'.tmp')
    os.replace(str(path)+'.tmp',path)
    seal(receipt,[pred,path],**rec)
