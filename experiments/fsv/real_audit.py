"""Cross-check chronology, predictive scores, teacher latency and paired loss inputs."""
from scipy.spatial.distance import pdist
from .forecast import *
from .base import *

def main():
    evidence=[]
    torch.set_num_threads(1)
    for name in NAMES:
        loc=REAL/name
        series,folds,library,indices,info=get_series(name)
        sample=read(loc/"samples.npz")
        selection=np.concatenate(indices)
        np.testing.assert_array_equal(sample["index"],selection)
        np.testing.assert_array_equal(sample["observed_targets"],series[selection,8:].astype("f"))
        for past,target in folds:
            assert not np.intersect1d(past[:,None]+np.arange(16),target[:,None]+np.arange(16)).size
        # Rebuild teacher coefficients; isolate actual linear inference from cache lookup.
        x=series[library,:8].reshape(len(library),-1)
        y=series[library,8:].reshape(len(library),-1)
        mu=x.mean(0)
        sd=x.std(0).clip(1e-6)
        z=(x-mu)/sd
        baseline=y.mean(0)
        coef=np.linalg.solve(z.T@z+np.eye(z.shape[-1]),z.T@(y-baseline))
        queries=series[indices[-1],:8].reshape(len(indices[-1]),-1)
        times=[]
        for _ in range(101):
            start=time.perf_counter()
            predictions=((queries-mu)/sd)@coef+baseline
            times.append(1e6*(time.perf_counter()-start)/len(queries))
        np.testing.assert_allclose(predictions.reshape(-1,8,4),sample["teacher"][-len(queries):],atol=1e-10,rtol=0)
        # Direct SciPy distance sums on every 10th test case of every M8 retrieval run.
        err=[]
        for seed in MODELS:
            tag=loc/f"M8_{seed}"
            output=read(tag.with_suffix(".npz"))
            z=output["z"].astype(float)
            y=sample["observed_targets"].astype(float)
            archive=pd.read_csv(tag.with_suffix(".csv")).query("split=='test' and task=='retrieval'")
            for i in range(0,len(archive),10):
                pos=len(z)-len(archive)+i
                idx=np.argsort(np.linalg.norm(z[:960]-z[pos],axis=1))[:32]
                paths=y[idx].reshape(32,-1)
                raw=np.linalg.norm(paths-y[pos].ravel(),axis=1).mean()-.5*pdist(paths).mean()
                err.append(abs(raw-archive.es.iloc[i]))
        assert max(err)<1e-11
        evidence.append(dict(dataset=name,checks=len(err),maximum_abs_error=max(err),teacher_mean_us=np.median(times),
                             first_test_origin=str(info["segments"][-2]+8),test_points=len(queries)))
    write_csv(AGG/"forecast_audit.csv",pd.DataFrame(evidence))
    print(evidence)

if __name__=="__main__":
    main()
