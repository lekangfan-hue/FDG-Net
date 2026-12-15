"""Analyze a complete, paired Phase 6 experiment. Never monitor interim effects."""
from collections import defaultdict
from hashlib import sha256
import json
import numpy as np
import pandas as pd

from experiments.rag_net_v1.common import digest, git, utc, write_csv, write_json
from fdgnet.rag_net.hierarchical_attribution import METHODS, COMPONENTS
from fdgnet.rag_net.variance_attribution import statistics
from .design import (DEST, PLAN, PILOT, SEEDS, SOURCE, SPEC, ROOT, signature,
                     label_hash, sample_roots, split, reference_roots)
from .verify_run import verify_metrics, verify_receipt, validate_reference
from .diagnostics import supervise
from .inference import PRIMARY, METRICS, intervals, comparisons, aggregate, gradient_rows


def audit_data(record, runs, base, seen):
    seed = record["seed"]
    train,test,h = split(seed)
    assert record["split_hash"]==h
    for role,banks in (("train",train),("test",test)):
        assert record[role+"_keys"]==[list(p.key) for p in banks]
        for bank in banks:
            assert bank.key not in seen["panels"]
            seen["panels"].add(bank.key)
            for history in bank.histories:
                key = sha256(history.tobytes()).digest()
                assert key not in seen["histories"]
                seen["histories"].add(key)
    with np.load(base/"train.npz") as archive, np.load(base/"reference.npz") as ref:
        validate_reference(ref)
        assert list(ref["data_seed"])==[p.key[2] for p in test]
        assert list(ref["mechanism"])==[p.key[0] for p in test]
        assert not set(archive.files)&{"reference_distance","stable","bins","oracle_gap","oracle_weights"}
        data = dict(archive)
        np.testing.assert_array_equal(data["x"],np.stack([p.histories for p in train]))
        np.testing.assert_array_equal(data["conditions"],np.stack([p.conditions for p in train]))
        np.testing.assert_array_equal(data["keys"],np.array([p.key for p in train]))
        np.testing.assert_array_equal(data["keys"][:,0],data["mechanism"])
        np.testing.assert_array_equal(data["keys"][:,2].astype(int),data["panel"])
        np.testing.assert_array_equal(data["anchor"],data["triples"][0])
        np.testing.assert_array_equal(ref["triplets"],data["triples"])
        assert runs.label_sha.eq(label_hash(data)).all()
        roots = sample_roots(data)
        reference = reference_roots(test)
        assert set(ref["reference_roots"])==reference and roots.isdisjoint(reference)
        assert seen["roots"].isdisjoint(roots|reference)
        seen["roots"].update(roots|reference)
    return data


def load():
    frames = defaultdict(list)
    records, checks, global_stats, gradients, files = [],[],[],[],[]
    seen = defaultdict(set)
    for seed in [PILOT,*SEEDS]:
        base = DEST/("pilot" if seed==PILOT else "replicates")/str(seed)
        record,runs = verify_receipt(base)
        assert record["seed"]==seed and record["pilot"]==(seed==PILOT)
        assert record["config_sha"]==digest(SPEC) and runs.data_seed.eq(seed).all()
        assert record["models"]==record["checkpoints_reloaded"]==12
        assert record["train_sha"]==record["files"]["train.npz"]
        assert record["reference_passed"]==20 and record["updates"]==1920
        for name,checksum in record["files"].items():
            path = base/name
            assert path.stat().st_size==record["sizes"][name]
            files.append(dict(data_replication=seed,pilot=record["pilot"],path=str(path.relative_to(ROOT)),
                              bytes=path.stat().st_size,sha256=checksum))
        data = audit_data(record,runs,base,seen)
        if seed==PILOT:
            continue
        records.append(record)
        for method in METHODS:
            w = data[method].ravel()
            global_stats.append(dict(data_replication=seed,method=method,**statistics(w),
                cv=record["cv"],ties=int((data["labels"]==0).sum()),
                decomposition_error=np.abs(data["mean_variance"]-data["h"]-data["f"]).max()))
        for name,frame in supervise(data,seed).items():
            frames[name].append(frame)
        gradients.extend(gradient_rows(base,seed))
        logs = pd.read_csv(base/"steps.csv")
        assert logs.updated.all() and np.isfinite(logs.loss).all() and len(logs)==record["updates"]
        assert not logs.duplicated(["method","model_seed","epoch","batch"]).any()
        epoch = logs.groupby(["data_seed","method","model_seed","epoch"]).agg(
            updates=("updated","sum"),loss=("loss","mean")).reset_index()
        assert len(epoch)==12*16 and epoch.updates.eq(10).all()
        frames["training_log"].append(epoch)
        frames["runs"].append(runs)
        frames["panel_metrics"].append(verify_metrics(base,runs))
        for item in json.loads((base/"reference.json").read_text()):
            attempts = item.pop("attempts")
            checks.append(dict(data_replication=seed,**item,attempt_count=len(attempts),
                               reference_method=attempts[-1]["method"],budget=attempts[-1]["budget"]))
        if seed%5==0:
            print("Audited through",seed,flush=True)
    assert len({r["commit"] for r in records})==1 and len(seen["panels"])==31*140
    assert len(checks)==600 and all(item["passed"] for item in checks)
    tables = {k:pd.concat(frames[k],ignore_index=True) for k in frames}
    tables.update(gradients=pd.DataFrame(gradients),reference_checks=pd.DataFrame(checks),
                  global_statistics=pd.DataFrame(global_stats),artifacts=pd.DataFrame(files))
    return tables,records,{k:len(v) for k,v in seen.items()}


def batch_differences(tables):
    keys = ["data_replication","model_seed","step"]
    def matrix(table,method,columns):
        frame = tables["batch_"+table]
        g = frame[frame.method==method].set_index(keys).sort_index()
        assert len(g)==9600 and g.index.is_unique
        return g[columns].to_numpy()
    slots = [f"slot_{i}" for i in range(12)]
    stats = ["total","square","ess"]
    rows = []
    for method,control in [(m,METHODS[1]) for m in METHODS]+[tuple(x) for x in PLAN["comparisons"]]:
        a,b = [matrix("weight_statistics",m,stats) for m in (method,control)]
        row = dict(method=method,control=control)
        for i,key in enumerate(stats):
            row[key] = a[:,i].mean()
            row[key+"_mad"] = np.abs(a[:,i]-b[:,i]).mean()
            row[key+"_max_abs"] = np.abs(a[:,i]-b[:,i]).max()
        for level,cols in (("mechanism",PLAN["mechanisms"]),("panel",slots)):
            x,y = [matrix(level+"_shares",m,cols) for m in (method,control)]
            tv = np.abs(x-y).sum(1)/2
            row[level+"_tv"] = tv.mean()
            row[level+"_tv_p95"] = np.quantile(tv,.95)
        rows.append(row)
    return pd.DataFrame(rows).drop_duplicates()


def summarize(tables):
    macro,mechanism = aggregate(tables["panel_metrics"])
    tables["by_replication"] = macro
    tables["mechanism_replications"] = mechanism
    tables["by_mechanism"] = mechanism.groupby(["mechanism","method"])[METRICS].mean().reset_index()
    tables["effects"],tables["paired_seed_effects"] = comparisons(macro)
    bounds = pd.DataFrame([dict(method=m,**intervals(g[PRIMARY])) for m,g in macro.groupby("method")])
    summary = macro.groupby("method")[METRICS].mean().loc[list(METHODS)]
    tables["summary"] = summary.join(bounds.set_index("method")[["low","high"]]).reset_index()
    tables["batch_differences"] = batch_differences(tables)
    tables["permutation_summary"] = tables["permutation_diagnostics"].groupby("method").agg(
        groups=("groups","sum"),unchanged=("unchanged_groups","sum"),changed=("changed_fraction","mean"),
        pearson=("pearson","mean"),spearman=("spearman","mean")).reset_index()
    rows = []
    for method,frame in tables["hierarchy_components"].groupby("method"):
        if method=="U-Hard":
            continue
        for level in COMPONENTS:
            rows.append(dict(method=method,level=level,mean_ss=frame[level].mean(),
                             **intervals(frame[level+"_fraction"])))
    tables["hierarchy_variance_summary"] = pd.DataFrame(rows)
    cols = ["gradient_norm","control_norm","cosine","relative_l2"]
    gradients = tables["gradients"].groupby(["method","control","data_replication"])[cols].mean()
    tables["gradient_summary"] = gradients.groupby(level=["method","control"]).mean().reset_index()


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    assert all((DEST/"replicates"/str(s)/"run.json").exists() for s in SEEDS)
    tables,records,counts = load()
    summarize(tables)
    for name,frame in tables.items():
        write_csv(DEST/(name+".csv"),frame)
    from .figures import render
    render()
    training = tables["global_statistics"].query("method=='U-Variance'")
    panels = tables["panel_metrics"]
    manifest = dict(completed=True,generated=utc(),base=PLAN["base_commit"],
        training_commit=records[0]["commit"],analysis_commit=git("rev-parse","HEAD"),
        config_sha=digest(SPEC),training_sources=signature(),
        analysis_sources={p.name:digest(p) for p in sorted(SOURCE.glob("*.py"))},
        preflight={name:digest(DEST/name) for name in ("seed_audit.json","regression.log",
                    "new_tests.log","gate_a.json","exploratory_v11.csv","exploratory_v11_means.csv")},
        formal_seeds=list(SEEDS),model_seeds=PLAN["model_seeds"],pilot_excluded=PILOT,
        pilot_receipt=digest(DEST/"pilot"/str(PILOT)/"run.json"),unique_including_pilot=counts,
        runs=len(tables["runs"]),updates=int(tables["runs"].updates.sum()),
        training_panels=sum(r["budget"]["train_panels"] for r in records),
        training_triplets=sum(r["budget"]["triplets"] for r in records),
        test_panels=len(tables["reference_checks"]),panel_predictions=len(panels),
        test_triplets=int(panels.drop_duplicates(["mechanism","data_seed"]).triplets.sum()),
        reference_passed=int(tables["reference_checks"].passed.sum()),
        checkpoints_reloaded=sum(r["checkpoints_reloaded"] for r in records),
        em_fits=sum(r["em_fits"] for r in records),max_em_steps=max(r["max_steps"] for r in records),
        max_residual=max(r["max_residual"] for r in records),
        decomposition_max_error=float(training.decomposition_error.max()),label_ties=int(training.ties.sum()),
        receipts={str(s):digest(DEST/"replicates"/str(s)/"run.json") for s in SEEDS},
        tables={name:digest(DEST/(name+".csv")) for name in tables},
        figures={path.name:digest(path) for path in sorted((DEST/"figures").glob("*"))})
    assert [manifest[k] for k in ("runs","updates","em_fits","panel_predictions","training_triplets",
              "test_triplets","reference_passed")]==[360,57600,86400,7200,604800,100800,600]
    assert len(manifest["figures"])==12
    write_json(DEST/"manifest.json",manifest)
    print(tables["effects"].to_string(index=False))


if __name__=="__main__":
    main()
