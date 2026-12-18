"""Validate held-out membership, costs, common exposures and raw scores independently."""
import sys
from collections import Counter
from scipy.spatial.distance import pdist
from .base import *
from experiments.rag_net_variance_attribution.crosscheck import exact_probability


def verify_models(loc,reference,target_indices,training_indices):
    i,j,k=reference["triplets"]
    truth=np.sign(reference["oracle_gap"][-len(target_indices):])
    totals=Counter()
    for seed in P["models"]:
        initial,schedules=set(),set()
        for method in P["four"]:
            rec=verify(loc/f"{method}_{seed}.json")
            initial.add(rec["initialization"])
            schedules.add(rec["schedule"])
            assert rec["updates"]==160 and rec["skipped"]==0
            out=read(loc/f"{method}_{seed}.npz")
            assert out["loss"].shape==(160,) and np.isfinite(out["loss"]).all()
            ix,n=np.unique(out["order"],return_counts=True)
            np.testing.assert_array_equal(ix,training_indices)
            assert n.min()==n.max()==1920//len(training_indices)
            z=out["z"][target_indices].astype(float)
            dist=np.array([pdist(x) for x in z])
            totals[method]+=int((1+truth*np.sign(dist[:,K]-dist[:,J])).sum())
        assert len(initial)==len(schedules)==1
    return totals


def seed_check(s):
    folder=path(s)
    ctx=read(folder/"context.npz")
    ref=read(folder/"oracle.npz")
    outputs=[]
    for m in P["grid"]:
        for r in P["grid"]:
            key=f"A{m}_{r}"
            obj=verify(folder/(key+".json"))
            assert obj["train_draws"]==120*8*24*5*r and obj["M"]==m and obj["R"]==r
            assert obj["em_residual"]<=CFG['em']['tolerance']
            with np.load(folder/(key+".npz")) as pool:
                u=pool["U"]
                assert u.shape==(145,24,5,28)
                raw_gap=u[...,K]-u[...,J]
                np.testing.assert_array_equal(pool["y"],np.sign(raw_gap.mean((1,2))))
                np.testing.assert_allclose(pool["variance"],raw_gap.mean(2).var(1,ddof=1)/B,rtol=1e-10)
                cv=np.median(pool["variance"][:120])
                np.testing.assert_array_equal(pool["w"],(pool["y"]!=0)*cv/(cv+pool['variance']))
                assert np.array_equal(ref["data_seed"][125:],ctx["keys"][125:,2].astype(int))
            counts=verify_models(folder/key,ref,np.arange(125,145),np.arange(120))
            outputs.append(dict(seed=s,cell=f"{m}_{r}",total=13440,**counts))
    verify(folder/"folds.json")
    for family in F:
        loc=folder/("omit_"+family)
        panel=read(loc/"teacher.npz")
        target=read(loc/"ref.npz")
        assert target["reference_passed"].all() and (target["mechanism"]==family).all()
        assert np.all(np.array(MECH)[panel["keep"]]!=family)
        assert np.all(np.array(MECH)[panel["test"]]==family)
        assert panel["cv"]==np.median(panel["variance"][panel["keep"]])
        assert len(panel["keep"])==96 and len(panel["test"])==4
        assert not np.array_equal(panel["scale"],ctx["scale"])
        counts=verify_models(loc,target,panel["test"],panel["keep"])
        outputs.append(dict(seed=s,cell=family,total=2688,**counts))
    return outputs


def verify_results():
    rows=[]
    for s in SEEDS:
        rows.extend(seed_check(s))
    out=pd.DataFrame(rows)
    write_csv(AGG/"integer_confirmation.csv",out)
    for key,table in (("grid",out[out.total==13440]),("transfer",out[out.total==2688])):
        saved=pd.read_csv(ST/(key+".csv"))
        for rec in saved.itertuples():
            if key=="grid":
                x=table[table.cell==rec.contrast]
                d=(x.M8-x.M2).to_numpy()
            else:
                x=table.groupby("seed")[P["four"]].sum()
                d=(x.M8-x[rec.contrast.split("-")[1]]).to_numpy()
            assert len(d)==30 and abs(d.mean()/13440-rec.mean)<1e-13
            assert abs(exact_probability(d)-rec.p)<1e-13
    print("Verified 270 budget cells and 150 source-only folds")

if __name__=="__main__":
    if len(sys.argv)>1:
        print(len(seed_check(int(sys.argv[1]))))
    else:
        verify_results()
