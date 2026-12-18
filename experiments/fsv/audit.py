"""Independent reconstruction from signed teacher pools, oracle distances and checkpoints."""
from .base import *
from experiments.rag_net_variance_attribution.crosscheck import exact_probability
from fdgnet.rag_net.training import state_digest
from fdgnet.rag_net.model import RAGNet
from scipy.spatial.distance import pdist
from fdgnet.rag_net.variance_attribution import components,weights


def prior_permutation():
    # Use aggregate data shipped with the base commit. Check all invariants here, no new training.
    loc=ROOT/"outputs/RAG-Net/Phase6/hierarchical_attribution"
    manifest=json.loads((loc/"manifest.json").read_text())
    for stem,v in manifest["tables"].items():
        assert digest(loc/(stem+".csv"))==v
    g=pd.read_csv(loc/"global_statistics.csv").query("method!='U-Hard'")
    assert g.groupby("data_replication")[["total","square","ess","coverage"]].nunique().eq(1).all().all()
    means=pd.read_csv(loc/"hierarchy_means.csv")
    means["mass"]=means["count"]*means["weight_mean"]
    rows=[]
    for key,q in means.groupby("level"):
        m=q.pivot(index=["data_replication","group"],columns="method",values="mass")
        for method in ("Anchor-Shuffle","Mechanism-Shuffle","Global-Shuffle"):
            diff=(m[method]-m["U-Variance"]).abs()
            if method=="Anchor-Shuffle" or (key=="mechanism" and method=="Mechanism-Shuffle"):
                assert diff.max()<1e-9
            rows.append(dict(level=key,method=method,mean_abs=diff.mean(),maximum=diff.max()))
    write_csv(AGG/"legacy_shuffles.csv",pd.DataFrame(rows))
    batch=pd.read_csv(loc/"batch_weight_statistics.csv")
    assert batch.total.min()>0 and len(batch)==57600


def check():
    prior_permutation()
    totals=[]
    max_error=0
    seen=set()
    seen_x=set()
    for s in SEEDS:
        b=path(s)
        ctx=read(b/"context.npz")
        ref=read(b/"oracle.npz")
        for h in ctx["raw_x"].reshape(-1,8,4):
            assert pack(h) not in seen_x
            seen_x.add(pack(h))
        for key,axis in (("x",(0,1,2)),("c",(0,1))):
            x=ctx["raw_"+key]
            np.testing.assert_array_equal((x-x[:120].mean(axis))/x[:120].std(axis).clip(1e-5),ctx[key])
        assert ref['reference_passed'].all()
        raw=ref["reference_distance"][125:]
        truth=np.sign(raw[:,K]-raw[:,J])
        assert np.array_equal(truth,np.sign(ref["oracle_gap"][125:]))
        for world in P["worlds"]:
            tag=world+"32_32"
            d=read(b/(tag+".npz"))
            assert (d['residual']<=CFG['em']['tolerance']).all()
            assert pack(d["U"]) not in seen
            seen.add(pack(d["U"]))
            assert np.median(d['variance'][:120])==d['cv']
            gaps=d['U'][:,:,:,K]-d['U'][:,:,:,J]
            np.testing.assert_array_equal(np.sign(gaps.mean((1,2))),d['y'])
            np.testing.assert_allclose(gaps.mean(2).var(1,ddof=1)/24,d["variance"],rtol=1e-11)
            np.testing.assert_allclose(d["variance"],d["history"]+d["future"],rtol=1e-10)
            np.testing.assert_array_equal(d["w"],d["cv"]/(d["cv"]+d["variance"]))
            for file in sorted((b/tag).glob("*.json")):
                meta=verify(file)
                net=RAGNet(4,8,ctx["c"].shape[-1],32,H["encoder"])
                net.load_state_dict(torch.load(file.with_suffix(".pt"),map_location="cpu",weights_only=True))
                assert state_digest(net)==meta['final_state']
                z=read(file.with_suffix(".npz"))["z"][125:]
                predicted=np.array([pdist(x) for x in z])
                credit=int((1+truth*np.sign(predicted[:,K]-predicted[:,J])).sum())
                totals.append(dict(seed=s,world=world,method=meta["method"],model=meta["model"],credit=credit))
    raw=pd.DataFrame(totals)
    assert len(raw)==1320 and len(seen)==90
    counts=raw.groupby(["seed","world","method"]).credit.sum()
    panel=pd.read_csv(AGG/"core_replications.csv").set_index(["seed","world","method"])
    max_error=(counts/13440-panel.accuracy).abs().max()
    assert max_error<1e-13
    wide=counts.xs("A",level="world").unstack()
    for family in ("geometry","factorial","ideal"):
        table=pd.read_csv(ST/(family+".csv"))
        p=[]
        for row in table.itertuples():
            if row.contrast=="interaction":
                delta=wide.D-wide.B-wide.C+wide.A
            else:
                u,v=row.contrast.split("-")
                delta=wide[u]-wide[v]
            assert abs(delta.mean()/13440-row.mean)<1e-13
            prob=exact_probability(delta.values)
            assert abs(prob-row.p)<1e-12
            p.append(prob)
        order=np.argsort(p)
        adjusted=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
        np.testing.assert_allclose(table.holm.values[order],adjusted,atol=1e-14)
    c=pd.read_csv(AGG/"correction.csv")
    err=(c.net-c.rer*c.ncr.fillna(0)+(1-c.rer)*c.ndr.fillna(0)).abs().max()
    assert err<1e-13
    write_json(DEST/"manifests/core_audit.json",dict(checkpoints=len(raw),distinct_histories=len(seen_x),
        pools=len(seen),max_accuracy_error=float(max_error),correction_error=float(err),
        integer_tests=11,prior_shuffles_checked=True))
    print("Audited",len(raw),max_error,err)


if __name__=="__main__":
    check()
