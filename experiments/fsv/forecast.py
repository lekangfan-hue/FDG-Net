"""Paired frozen heads and historical retrieval. CPU timing uses one thread."""
from torch import nn
from torch.nn import functional as func
from .forecast_data import *
from .train import fit,labels,fresh,plan


class Residual(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.f=nn.Sequential(nn.GELU(),nn.Conv1d(32,32,3,dilation=d,padding=d),
                             nn.GELU(),nn.Conv1d(32,32,3,dilation=d,padding=d))

    def forward(self,x):
        return x+self.f(x)


class TS2Vec(nn.Module):
    """Short-window variant with masked timestamp views and hierarchical contrast."""
    def __init__(self):
        super().__init__()
        self.linear=nn.Linear(4,32)
        self.encoder=nn.Sequential(*(Residual(d) for d in (1,2,4,8)),nn.Dropout(.1))

    def encode(self,x):
        y=self.linear(x)
        if self.training:
            y=y*torch.empty_like(y[:,:,:1]).bernoulli_(.5)
        return self.encoder(y.transpose(1,2)).transpose(1,2)

    def forward(self,x):
        return self.encode(x).amax(1)

    @staticmethod
    def contrast(x,y):
        v=torch.cat([x,y],1)
        n=v.shape[1]
        logit=v@v.transpose(1,2)
        logit=logit.masked_fill(torch.eye(n,dtype=torch.bool,device=v.device),-torch.inf)
        target=(torch.arange(n,device=x.device)+n//2)%n
        return func.cross_entropy(logit.flatten(0,1),target.repeat(len(x)))

    def loss(self,x,rng):
        length=int(rng.integers(2,9))
        left=int(rng.integers(9-length))
        right=left+length
        lo=int(rng.integers(left+1))
        hi=int(rng.integers(right,9))
        a=self.encode(x[:,lo:right])[:,-length:]
        b=self.encode(x[:,left:hi])[:,:length]
        levels=[]
        while True:
            term=self.contrast(a.transpose(0,1),b.transpose(0,1))*.5
            if a.size(1)==1:
                levels.append(term)
                break
            levels.append(term+.5*self.contrast(a,b))
            a,b=[func.max_pool1d(z.transpose(1,2),2).transpose(1,2) for z in (a,b)]
        return torch.stack(levels).mean()


class SimTS(nn.Module):
    """Multiscale temporal features with a stopped latent future target."""
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.Conv1d(4,8,k) for k in (1,2,4,8)])
        self.predict=nn.Sequential(nn.Linear(32,64),nn.ReLU(),nn.Linear(64,8*32))

    def encode(self,x):
        v=x.transpose(1,2)
        return torch.cat([func.gelu(layer(func.pad(v,(layer.kernel_size[0]-1,0))))
                          for layer in self.layers],1).transpose(1,2)

    def forward(self,x):
        return self.encode(x)[:,-1]

    def loss(self,x,y):
        z=self.predict(self(x)).reshape(len(x),8,32)
        return -func.cosine_similarity(z,self.encode(y).detach(),dim=-1).mean()


def train(data,method,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x=torch.as_tensor(data["x"])
    y=torch.as_tensor(data["observed_targets"])
    c=torch.zeros(len(x),4)
    direct=None
    if method in GEOM:
        lab,w=labels(data,method)
        model,meta,hist=fit(x[:960].view(120,8,8,4),c[:960].view(120,8,4),torch.as_tensor(Q),
                           torch.tensor(lab,dtype=torch.float32),torch.tensor(w,dtype=torch.float32),seed,H)
        assert meta["updates"]==160 and meta["skipped"]==0
        loss=[row["loss"] for row in hist]
    else:
        if method=="Supervised":
            model=fresh(x,c,seed)
            model.forecast_head=nn.Linear(32,32)
        else:
            model=TS2Vec() if method=="TS2Vec" else SimTS()
        optimizer=torch.optim.AdamW(model.parameters(),**H["optimizer"])
        loss=[]
        for ix in plan(seed,120,"M2"):
            j=(ix[:,None]*8+np.arange(8)).ravel()
            if method=="Supervised":
                error=func.mse_loss(model.forecast_head(model(x[j],c[j])),y[j].flatten(1))
            elif method=="TS2Vec":
                error=model.loss(x[j],rng)
            else:
                error=model.loss(x[j],y[j])
            optimizer.zero_grad(set_to_none=True)
            assert torch.isfinite(error)
            error.backward()
            optimizer.step()
            loss.append(error.item())
    model.eval()
    with torch.no_grad():
        t=time.perf_counter()
        if method in ("TS2Vec","SimTS"):
            z=model(x)
        else:
            z=model(x,c)
        if method=="Supervised":
            direct=model.forecast_head(z).reshape(-1,8,4).numpy()
        latency=(time.perf_counter()-t)*1e6/len(x)
    return z.numpy(),direct,model,loss,latency


def score(paths,truth):
    """Draw order [origin, sample, horizon, channel]."""
    n,m=paths.shape[:2]
    assert m==32 and np.isfinite(paths).all()
    def terms(x,start):
        z=x.reshape(len(x),m,-1)
        cross=np.linalg.norm(z-truth[start:start+len(x)].reshape(len(x),1,-1),axis=2).mean(1)
        within=torch.cdist(torch.from_numpy(z),torch.from_numpy(z),compute_mode="donot_use_mm_for_euclid_dist").numpy().sum((1,2))
        return np.stack([cross-within/(2*m*(m-1)),cross-within/(2*m*m)],axis=1)
    parts=[]
    for start in range(0,n,256):
        parts.append(terms(paths[start:start+256],start))
    fair,biased=np.concatenate(parts).T
    sorted_paths=np.sort(paths,axis=1)
    coeff=(2*np.arange(m)-m+1)[None,:,None,None]
    term=(coeff*sorted_paths).sum(1)
    diff=np.abs(paths-truth[:,None]).mean(1)
    err=paths.mean(1)-truth
    low,high=np.quantile(paths,[.05,.95],axis=1)
    mean=lambda v:v.mean((1,2))
    return dict(es=fair,es_biased=biased,crps=mean(diff-term/(m*(m-1))),
                crps_biased=mean(diff-term/m**2),mae=mean(np.abs(err)),mse=mean(err**2),
                coverage=mean((truth>=low)&(truth<=high)),width=mean(high-low))


def forecasts(data,z,direct,model):
    lib,cal,valid,test=np.split(np.arange(len(z)),np.cumsum(data["counts"])[:-1])
    observed=data["observed_targets"].astype(float)
    assert data["index"][lib].max()+15<data["index"][valid].min()
    # Fit the regression head once. Time its application separately from fitting.
    train=z[lib].reshape(960,-1).astype(float)
    mean=train.mean(0)
    std=train.std(0).clip(1e-6)
    design=(train-mean)/std
    y=observed[lib].reshape(960,-1)
    base=y.mean(0)
    coef=np.linalg.solve(design.T@design+np.eye(train.shape[1]),design.T@(y-base))
    def head(ix):
        return (((z[ix].reshape(len(ix),-1)-mean)/std)@coef+base).reshape(-1,8,4)
    calibration=head(cal)
    if model=="Teacher":
        # The direct predictor uses cached cross-time ridge means.
        calibration=direct[cal]
    for split,ix in [("val",valid),("test",test)]:
        rg=np.random.default_rng(stream_seed("residuals",split))
        residual_ix=rg.integers(len(cal),size=(len(ix),32))
        for task in (["head","retrieval","direct"] if model=="Supervised" else ["head","retrieval"]):
            start=time.perf_counter()
            if task=="retrieval":
                target=z[ix].reshape(len(ix),-1).astype(float)
                dist=(train**2).sum(1)[None,:]-2*target@train.T
                neighbors=np.argpartition(dist,31,axis=1)[:,:32]
                assert (data["index"][lib[neighbors]]+15<data["index"][ix,None]).all()
                paths=observed[lib[neighbors]]
            else:
                if model=="Teacher" or task=="direct":
                    prediction=direct[ix]
                    residual=observed[cal]-direct[cal]
                else:
                    prediction=head(ix)
                    residual=observed[cal]-calibration
                paths=prediction[:,None]+residual[residual_ix]
            micros=1e6*(time.perf_counter()-start)/len(ix)
            yield split,task,ix,micros,score(paths,observed[ix])


def run(name,seed):
    loc=REAL/name
    verify(loc/"teacher.json")
    data=read(loc/"samples.npz")
    for method in ["Teacher","Supervised","TS2Vec","SimTS",*GEOM]:
        if method=="Teacher" and seed!=MODELS[0]:
            continue
        tag=loc/f"{method}_{seed}"
        if tag.with_suffix(".json").exists():
            verify(tag.with_suffix(".json"))
            continue
        t=time.time()
        files=[]
        if method=="Teacher":
            z=direct=data["teacher"]
            latency,loss=0,[]
        else:
            z,direct,model,loss,latency=train(data,method,seed)
            files.append(tag.with_suffix(".pt"))
            torch.save(model.state_dict(),files[-1])
        seconds=time.time()-t
        assert np.isfinite(z).all()
        tables=[]
        for split,task,ix,us,metrics in forecasts(data,z,direct,method):
            tables.append(pd.DataFrame(dict(dataset=name,seed=seed,method=method,split=split,task=task,
                origin=data["index"][ix]+8,encoder_us=latency,query_us=us,**metrics)))
        files.extend([tag.with_suffix(".csv"),tag.with_suffix(".npz")])
        write_csv(files[-2],pd.concat(tables))
        save(files[-1],z=z,loss=loss,direct=direct if direct is not None else np.array([]))
        seal(tag.with_suffix(".json"),files,train_seconds=seconds,steps=len(loss),
             method=method,seed=seed,dataset=name,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        print(name,seed,method,len(loss),flush=True)


if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for dataset in NAMES:
        run(dataset,int(sys.argv[1]))
