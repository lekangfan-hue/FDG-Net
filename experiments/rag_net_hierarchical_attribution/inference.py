"""V1.1 seed-level inference adapted to the frozen six-comparison family."""
import numpy as np
import pandas as pd
from experiments.v2_3_1_robustness.exact import exact_sign_flip
from fdgnet.ucogl.statistics import holm_adjust
from fdgnet.rag_net.hierarchical_attribution import METHODS
from .design import PLAN, SEEDS

PRIMARY = PLAN["primary_metric"]
METRICS = [PRIMARY,*PLAN["secondary_metrics"]]
ID = ["data_replication","mechanism","data_seed","method"]


def intervals(values):
    x = np.asarray(values,dtype=float)
    if x.shape!=(30,) or not np.isfinite(x).all():
        raise ValueError("Expected exactly 30 valid observations")
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    order = rng.integers(len(x),size=(PLAN["bootstrap_draws"],len(x)))
    low,high = np.quantile(x[order].mean(axis=1),[.025,.975])
    return dict(mean=x.mean(),low=low,high=high)


def comparisons(macro):
    wide = macro.pivot(index="data_replication",columns="method",values=PRIMARY).sort_index()
    assert list(wide.index)==list(SEEDS)
    rows,raw = [],[]
    for index,(a,b) in enumerate(PLAN["comparisons"],1):
        values = wide[a]-wide[b]
        # One half-credit per tie. Remove rounding error before exact sign tests.
        unit = 2*2*20*168
        scaled = np.rint(values.to_numpy()*unit)
        np.testing.assert_allclose(values,scaled/unit,atol=1e-14,rtol=0)
        d = scaled/unit
        key = dict(comparison=index,method=a,control=b)
        rows.append(dict(**key,**intervals(d),n_seeds=len(d),positive=int((d>0).sum()),
                         ties=int((d==0).sum()),dz=d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else np.nan,
                         p_exact=exact_sign_flip(scaled)))
        raw.extend(dict(**key,data_replication=s,accuracy=wide.loc[s,a],control_accuracy=wide.loc[s,b],
                        delta=value) for s,value in zip(wide.index,d))
    effects = pd.DataFrame(rows)
    effects["negative"] = effects.n_seeds-effects.positive-effects.ties
    delta = np.array([x["delta"] for x in raw]).reshape(6,30)
    np.testing.assert_allclose(delta[0],delta[1:].sum(axis=0),rtol=0,atol=1e-15)
    effects["p_holm"] = holm_adjust(effects.p_exact)
    effects["supported"] = ((effects.n_seeds==30)&(effects.low>0)&
                            (effects.p_holm<PLAN["alpha"])&(effects.positive>=PLAN["min_positive"]))
    return effects,pd.DataFrame(raw)


def gradient_rows(base,seed):
    with np.load(base/"gradients.npz") as gradients:
        for model_seed in PLAN["model_seeds"]:
            for a,b in PLAN["comparisons"]:
                u,v = (gradients[f"{name}_{model_seed}"].astype(float) for name in (a,b))
                norm_u,norm_v = np.linalg.norm(u),np.linalg.norm(v)
                assert norm_u>0 and norm_v>0
                yield dict(data_replication=seed,model_seed=model_seed,method=a,control=b,
                           gradient_norm=norm_u,control_norm=norm_v,cosine=(u@v)/(norm_u*norm_v),
                           relative_l2=np.linalg.norm(u-v)/norm_v)


def aggregate(scores, seeds=SEEDS):
    assert set(scores.data_replication)==set(seeds) and set(scores.method)==set(METHODS)
    counts = scores.groupby(ID).model_seed.nunique()
    if len(counts)!=len(seeds)*20*len(METHODS) or not counts.eq(2).all() or len(scores)!=len(seeds)*20*len(METHODS)*2:
        raise ValueError("Unpaired model repeats")
    panel = scores.groupby(ID)[METRICS].mean()
    assert panel[PRIMARY].notna().all()
    grouped = panel.groupby(level=["data_replication","mechanism","method"])
    assert grouped.size().eq(4).all()
    mechanism = grouped.mean()
    by_seed = mechanism.groupby(level=["data_replication","method"])
    assert by_seed.size().eq(5).all()
    return by_seed.mean().reset_index(),mechanism.reset_index()
