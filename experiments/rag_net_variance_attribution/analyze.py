"""Analyze complete replications only. Each independent seed has unit weight."""
import json
import numpy as np
import pandas as pd
from experiments.rag_net_v1.common import digest,git,utc,write_csv,write_json
from experiments.v2_3_1_robustness.exact import exact_sign_flip
from fdgnet.ucogl.statistics import holm_adjust
from fdgnet.rag_net.variance_attribution import METHODS, PAIRS, statistics,components,weights
from .design import DEST,PLAN,PILOT,SEEDS,SOURCE,SPEC,signature,label_hash,sample_roots,split,reference_roots
from .verify_run import verify_metrics,verify_receipt,validate_reference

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
    effects["p_holm"] = holm_adjust(effects.p_exact)
    effects["supported"] = ((effects.n_seeds==30)&(effects.low>0)&
                            (effects.p_holm<PLAN["alpha"])&(effects.positive>=PLAN["min_positive"]))
    return effects,pd.DataFrame(raw)


def summarize_weights(data,seed):
    panel_rows,anchor_rows,parts = [],[],[]
    cv = float(data["cv"])
    assert cv==np.median(data["mean_variance"])
    anchors = data["triples"][0]
    for i,key in enumerate(data["keys"]):
        identity = dict(data_replication=seed,mechanism=key[0],panel_seed=int(key[2]))
        # Restore gap_arrays' Q-major strides after NPZ's C-order serialization.
        # NumPy's reduction order then matches the generation step bit for bit.
        archived = data["U"][i]
        gaps = np.ascontiguousarray(archived.transpose(2,0,1)).transpose(1,2,0)
        item = components(gaps)
        for k,v in item.items():
            np.testing.assert_array_equal(v,data[k][i])
        y,ws,roots = weights(item,anchors,cv,PLAN["shuffle_seed"],tuple(key))
        np.testing.assert_array_equal(roots,data["shuffle_roots"][i])
        np.testing.assert_array_equal(y,data["labels"][i,0])
        parts.append(dict(**identity,cv=cv,negative_history=int((item["history"]<0).sum()),
            decomposition_error=np.max(np.abs(item["h"]+item["f"]-item["mean_variance"])),
            label_ties=int((y==0).sum()),history_mean=item["history"].mean(),
            future_mean=item["future"].mean(),mean_variance=item["mean_variance"].mean()))
        for method,w in ws.items():
            np.testing.assert_array_equal(w,data[method][i,0])
            panel_rows.append(dict(**identity,method=method,**statistics(w)))
        for a,b in PAIRS:
            for j in np.unique(anchors):
                native,shuffled = ws[a][anchors==j],ws[b][anchors==j]
                anchor_rows.append(dict(**identity,method=a,anchor=int(j),
                    changed=int((native!=shuffled).sum()),distinct=len(np.unique(native)),
                    minimum=native.min(),maximum=native.max(),**statistics(native)))
    return panel_rows,anchor_rows,parts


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


def aggregate(scores):
    counts = scores.groupby(ID).model_seed.nunique()
    if len(counts)!=30*20*7 or not counts.eq(2).all() or len(scores)!=30*20*7*2:
        raise ValueError("Unpaired model repeats")
    panel = scores.groupby(ID)[METRICS].mean()
    assert panel[PRIMARY].notna().all()
    grouped = panel.groupby(level=["data_replication","mechanism","method"])
    assert grouped.size().eq(4).all()
    mechanism = grouped.mean()
    by_seed = mechanism.groupby(level=["data_replication","method"])
    assert by_seed.size().eq(5).all()
    return by_seed.mean().reset_index(),mechanism.reset_index()


def read_data():
    summary,events,panels,steps,weights_by_panel,anchors,parts,grads,refs = ([] for _ in range(9))
    samples = {name:[] for name in ("history","future","h","f","mean_variance",*METHODS)}
    seen_roots,seen_panels,seen_histories = set(),set(),set()
    pilot,_ = verify_receipt(DEST/"pilot"/str(PILOT))
    for seed in SEEDS:
        base = DEST/"replicates"/str(seed)
        record,runs = verify_receipt(base)
        assert record["seed"]==seed and not record["pilot"] and record["sources"]==pilot["sources"]
        assert record["config_sha"]==digest(SPEC) and record["reference_passed"]==20
        assert record["checkpoints_reloaded"]==14 and record["models"]==14
        assert record["train_sha"]==record["files"]["train.npz"]
        assert runs.data_seed.eq(seed).all()
        train,test,split_hash = split(seed)
        assert split_hash==record["split_hash"]
        for bank in train+test:
            assert bank.key not in seen_panels
            seen_panels.add(bank.key)
            for history in bank.histories:
                key = history.tobytes()
                assert key not in seen_histories
                seen_histories.add(key)
        with np.load(base/"train.npz") as archive, np.load(base/"reference.npz") as targets:
            validate_reference(targets)
            assert list(targets["data_seed"])==[bank.key[2] for bank in test]
            assert list(targets["mechanism"])==[bank.key[0] for bank in test]
            assert not set(archive.files)&{"reference_distance","stable","bins","oracle_gap","oracle_weights"}
            data = dict(archive)
            assert runs.label_sha.eq(label_hash(data)).all()
            np.testing.assert_array_equal(data["x"],np.stack([bank.histories for bank in train]))
            np.testing.assert_array_equal(data["conditions"],np.stack([bank.conditions for bank in train]))
            train_roots = sample_roots(data)
            test_roots = reference_roots(test)
            assert train_roots.isdisjoint(test_roots) and set(targets["reference_roots"])==test_roots
            assert seen_roots.isdisjoint(train_roots|test_roots)
            seen_roots.update(train_roots|test_roots)
            p,a,c = summarize_weights(data,seed)
            weights_by_panel.extend(p)
            anchors.extend(a)
            parts.extend(c)
            for name in samples:
                samples[name].append(data[name].ravel())
        grads.extend(gradient_rows(base,seed))
        logs = pd.read_csv(base/"steps.csv")
        assert logs.updated.all() and np.isfinite(logs.loss).all() and len(logs)==record["updates"]
        epoch = logs.groupby(["data_seed","method","model_seed","epoch"]).agg(
            updates=("updated","sum"),loss=("loss","mean")).reset_index()
        assert len(epoch)==14*16 and epoch.updates.eq(10).all()
        steps.append(epoch)
        summary.append(record)
        events.append(runs)
        panels.append(verify_metrics(base,runs))
        refs.extend(dict(data_replication=seed,**r) for r in json.loads((base/"reference.json").read_text()))
        if seed%5==0:
            print("Verified through",seed,flush=True)
    assert len({r["commit"] for r in summary})==1 and len(seen_panels)==4200
    assert len(refs)==600 and all(item["passed"] for item in refs)
    tables = dict(runs=pd.concat(events),panel_metrics=pd.concat(panels),training_log=pd.concat(steps),
                  train_support=pd.DataFrame(weights_by_panel),anchor_diagnostics=pd.DataFrame(anchors),
                  variance_components=pd.DataFrame(parts),gradients=pd.DataFrame(grads),
                  reference_checks=pd.DataFrame(refs).drop(columns="attempts"))
    return tables,summary,{k:np.concatenate(v) for k,v in samples.items()}


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    tables,records,samples = read_data()
    by_seed,mechanism = aggregate(tables["panel_metrics"])
    tables["by_replication"] = by_seed
    tables["mechanism_replications"] = mechanism
    tables["by_mechanism"] = mechanism.groupby(["mechanism","method"])[METRICS].mean().reset_index()
    tables["effects"],tables["paired_seed_effects"] = comparisons(by_seed)
    summary = by_seed.groupby("method")[METRICS].mean().loc[list(METHODS)]
    bounds = pd.DataFrame([dict(method=m,**intervals(g[PRIMARY])) for m,g in by_seed.groupby("method")])
    support = tables["train_support"]
    support["ess"] = support.ess.astype(float)
    support["ess_fraction"] = support.ess/168
    stats = support.groupby("method")[["weight_mean","weight_std","coverage","ess","ess_fraction"]].mean()
    tables["summary"] = summary.join(bounds.set_index("method")[["low","high"]]).join(stats).reset_index()
    diagnostics = tables["anchor_diagnostics"]
    diagnostics["ess"] = diagnostics.ess.astype(float)
    diagnostics["constant"] = diagnostics.distinct==1
    diagnostics["unchanged"] = diagnostics.changed==0
    checks = diagnostics.groupby("method").agg(anchors=("anchor","size"),changed_terms=("changed","sum"),
              constant_anchors=("constant","sum"),unchanged_anchors=("unchanged","sum"),
              least_changed=("changed","min"))
    checks["change_rate"] = checks.changed_terms/(checks.anchors*21)
    checks["unchanged_nonconstant"] = checks.unchanged_anchors-checks.constant_anchors
    tables["weight_diagnostics"] = checks.reset_index()
    gradients = tables["gradients"]
    grad_columns = ["gradient_norm","control_norm","cosine","relative_l2"]
    grad_seeds = gradients.groupby(["method","control","data_replication"])[grad_columns].mean()
    tables["gradient_summary"] = grad_seeds.groupby(level=["method","control"]).mean().reset_index()
    percentiles = [0,1,5,25,50,75,95,99,100]
    tables["distributions"] = pd.DataFrame([dict(field=name,mean=x.mean(),std=x.std(),
        **dict(zip([f"p{p}" for p in percentiles],np.percentile(x,percentiles)))) for name,x in samples.items()])
    for name,frame in tables.items():
        write_csv(DEST/(name+".csv"),frame)
    from .figures import render
    render(tables,samples)
    parts = tables["variance_components"]
    manifest = dict(completed=True,generated=utc(),base=PLAN["base"],training_commit=records[0]["commit"],
        analysis_commit=git("rev-parse","HEAD"),config_sha=digest(SPEC),training_sources=signature(),
        analysis_sources={name:digest(SOURCE/name) for name in ("analyze.py","figures.py","crosscheck.py")},
        preflight={name:digest(DEST/name) for name in ("seed_audit.json","regression.log","prepilot_failed_test.log")},
        formal_seeds=list(SEEDS),model_seeds=PLAN["model_seeds"],pilot_excluded=PILOT,
        pilot_receipt=digest(DEST/"pilot"/str(PILOT)/"run.json"),
        runs=len(tables["runs"]),updates=int(tables["runs"].updates.sum()),
        training_panels=len(parts),test_panels=len(tables["reference_checks"]),
        reference_passed=int(tables["reference_checks"].passed.sum()),
        checkpoints_reloaded=sum(r["checkpoints_reloaded"] for r in records),
        em_fits=sum(r["em_fits"] for r in records),max_em_steps=max(r["max_steps"] for r in records),
        max_residual=max(r["max_residual"] for r in records),negative_history=int(parts.negative_history.sum()),
        decomposition_max_error=float(parts.decomposition_error.max()),label_ties=int(parts.label_ties.sum()),
        receipts={str(s):digest(DEST/"replicates"/str(s)/"run.json") for s in SEEDS},
        tables={name:digest(DEST/(name+".csv")) for name in tables},
        figures={path.name:digest(path) for path in sorted((DEST/"figures").glob("*"))})
    assert (manifest["runs"],manifest["updates"],manifest["em_fits"])==(420,67200,86400)
    write_json(DEST/"manifest.json",manifest)
    print(tables["effects"].to_string(index=False))
    print(tables["summary"].to_string(index=False))


if __name__=="__main__":
    main()
