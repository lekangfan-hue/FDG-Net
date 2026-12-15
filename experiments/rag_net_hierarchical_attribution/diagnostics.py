"""Verify the archived supervision and all scheduled batches without using performance."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from fdgnet.rag_net.hierarchical_attribution import METHODS, COMPONENTS, LEVELS, validate, decompose, batch_stats
from fdgnet.rag_net.variance_attribution import components, statistics
from .design import PLAN, grouping, schedule, assign


def batches(data, seed):
    frame, mechanisms, panels = [], [], []
    m = data["mechanism"]
    for s,order in zip(PLAN["model_seeds"],data["schedule"]):
        np.testing.assert_array_equal(order,schedule(s))
        for method in METHODS:
            stats,shares,rho = batch_stats(data[method][:,0],order,m)
            if method==METHODS[1]:
                original = stats,shares,rho
            if method in METHODS[2:4]:
                for k,v in stats.items():
                    np.testing.assert_allclose(v,original[0][k],atol=1e-12,rtol=1e-14)
                np.testing.assert_array_equal(shares,original[1])
                np.testing.assert_array_equal(rho,original[2])
            key = dict(data_replication=seed,model_seed=s,method=method,step=np.arange(1,161))
            frame.append(pd.DataFrame(dict(**key,**stats)))
            mechanisms.append(pd.DataFrame(dict(**key,**dict(zip(np.unique(m),rho.T)))))
            # Column j is the jth panel of that step, identity in the recorded order.
            cols = {f"slot_{i}":v for i,v in enumerate(shares.T)}
            cols.update({f"panel_{i}":ix for i,ix in enumerate(order.T)})
            panels.append(pd.DataFrame(dict(**key,**cols)))
    return dict(zip(("batch_weight_statistics","batch_mechanism_shares","batch_panel_shares"),
                    map(pd.concat,(frame,mechanisms,panels))))


def supervise(data,seed):
    valid = data["labels"][:,0]!=0
    original = data["U-Variance"][:,0]
    ids = grouping(data)
    assert np.array_equal(np.bincount(ids[2]),np.full(8,21))
    for i,archived in enumerate(data["U"]):
        gaps = np.ascontiguousarray(archived.transpose(2,0,1)).transpose(1,2,0)
        for k,v in components(gaps).items():
            np.testing.assert_array_equal(v,data[k][i])
    np.testing.assert_array_equal(np.sign(data["mean"]),data["labels"][:,0])
    for k,v in assign(data,seed).items():
        np.testing.assert_array_equal(v,data[k])
    for k,axes,prefix in (("x",(0,1,2),"x"),("conditions",(0,1),"c")):
        np.testing.assert_array_equal(data[k].mean(axes),data[prefix+"_mean"])
        np.testing.assert_array_equal(data[k].std(axes).clip(1e-5),data[prefix+"_std"])
    ss,details,means,support = [],[],[],[]
    for method in METHODS:
        key = dict(data_replication=seed,method=method)
        w = data[method][:,0]
        sums,group_means = decompose(w,valid,ids)
        fractions = {k+"_fraction":sums[k]/sums["total_ss"] if sums["total_ss"] else np.nan
                     for k in COMPONENTS}
        ss.append(dict(**key,**sums,**fractions))
        for group,(n,value) in group_means.items():
            means.append(dict(**key,level=COMPONENTS[len(group)-1],group="/".join(map(str,group)),
                              count=n,weight_mean=value))
        support.append(pd.DataFrame(dict(**key,panel_index=np.arange(len(w)),panel_seed=data["panel"],
                         mechanism=data["mechanism"],ties=(~valid).sum(1),**statistics(w))))
        if method in METHODS[2:]:
            level = LEVELS[METHODS.index(method)-2]
            checks = validate(original,w,data[level+"_source"],valid,ids,level)
            a,b = original[valid],w[valid]
            details.append(dict(**key,**checks,**statistics(w.ravel()),pearson=np.corrcoef(a,b)[0,1],
                                spearman=spearmanr(a,b).statistic))
    return dict(hierarchy_components=pd.DataFrame(ss),hierarchy_means=pd.DataFrame(means),
                permutation_diagnostics=pd.DataFrame(details),train_support=pd.concat(support),
                **batches(data,seed))
