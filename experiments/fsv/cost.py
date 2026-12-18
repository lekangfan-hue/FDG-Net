"""Separate paid teacher/oracle costs from fitting; collect per-update histories."""
from .base import *
def main():
    pools,oracle,loss=[],[],[]
    for s in SEEDS:
        b=path(s)
        for world in P["worlds"]:
            tag=world+"32_32"
            rec=verify(b/(tag+".json"))
            rec.pop("files")
            pools.append(rec)
            for file in sorted((b/tag).glob("*.npz")):
                v=read(file)["loss"]
                if v.size:
                    method,model=file.stem.split("_")
                    assert v.size==160 and np.isfinite(v).all()
                    loss.append(dict(seed=s,world=world,method=method,model=int(model),
                                     **{f"step_{i+1}":value for i,value in enumerate(v)}))
        o=verify(b/"oracle.json")
        oracle.append(dict(seed=s,seconds=o["seconds"],panels=len(o["checks"]),
                           normalization_draws=verify(b/"context.json")["scale_draws"]))
    write_csv(AGG/"core_pools.csv",pd.DataFrame(pools))
    write_csv(AGG/"oracle_cost.csv",pd.DataFrame(oracle))
    write_csv(AGG/"training_losses.csv",pd.DataFrame(loss))
    assert len(loss)==1260
    print(pd.DataFrame(pools).agg(dict(samples="sum",wall="sum",score_seconds="sum",em_max="max",em_residual="max")))
    print(pd.read_csv(AGG/"model_cost.csv").agg(dict(updates="sum",train_seconds="sum",peak_gpu_mb="max",peak_rss_mb="max")))
if __name__=="__main__":
    main()
