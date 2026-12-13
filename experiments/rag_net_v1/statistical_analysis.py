"""Gate A. Keep the directional and common-label comparisons distinct."""
import json
import numpy as np
import pandas as pd
from experiments.v2_3_2_theory_validation.statistical_tests import interval, adjust, PLAN
from .common import (CFG, OUT, REL, SPEC, NAMES, write_csv, write_json,
                     digest, git, signature, utc)

STATS = OUT/"statistics"
INDEX = ["data_seed","mechanism","dimension","M","R"]
RAG = "cantelli_cross_fitted"
FULL = ["uniform","gap_only","variance_only","cantelli_plugin"]
GATE = CFG["gate_a"]


def aggregate(data, extras=()):
    keys = [*extras,"scope","method"]
    gb = data.groupby(keys,observed=True)
    numeric = data.select_dtypes(include="number").columns.difference(INDEX)
    means = gb[numeric].mean()
    by_seed = data.groupby([*keys,"data_seed"],observed=True)[numeric].mean()
    means[numeric] = by_seed.groupby(level=keys).mean()
    means["cells"] = gb.size()
    means["cells_auroc"] = gb.auroc.count()
    means["cells_spearman"] = gb.spearman.count()
    for i in range(6):
        num,den,rate = (f"bin{i}_errors",f"bin{i}_n",f"bin{i}_rate") if i<5 else (
            "high_errors","n_high","high_error_rate")
        means[num+"_total"] = gb[num].sum()
        means[den+"_total"] = gb[den].sum()
        means[rate] = means[num+"_total"]/means[den+"_total"].replace(0,np.nan)
    return means.reset_index()


def contrasts(native,common):
    rows, seeds = [], []
    for family,table,comparators in [
        ("gate",native,[GATE["comparator"]]),
        ("common_label",common,GATE["secondary"]),
        ("split_label",native,["gap_agreement","agreement","history_only","future_only"])]:
        for scope in GATE["scopes"]:
            part = table[table.scope==scope].set_index(INDEX+["method"])
            for metric in GATE["primary"]:
                wide = part[metric].unstack("method")
                for name in comparators:
                    paired = wide[[RAG,name]].dropna()
                    byseed = paired.groupby(level="data_seed").mean()
                    effect = (byseed[RAG]-byseed[name])*(1 if metric=="auroc" else -1)
                    keys = dict(family=family,scope=scope,metric=metric,control=name)
                    rows.append(dict(**keys,cells=len(paired),rag=byseed[RAG].mean(),
                                     comparison=byseed[name].mean(),improved=int((effect>0).sum()),
                                     **interval(effect,test=True)))
                    for s,val in effect.items():
                        seeds.append(dict(**keys,data_seed=s,effect=val,
                                          rag=byseed.loc[s,RAG],comparison=byseed.loc[s,name]))
    return adjust(pd.DataFrame(rows),["family"]), pd.DataFrame(seeds)


def main():
    run = json.loads((REL/"validation.json").read_text())
    assert run["completed"] and run["cells"]==8000 and run["config_sha"]==digest(SPEC)
    assert run["scale_sha"]==digest(REL/"scales.json")
    assert len(run["data_seeds"]) == 20
    assert PLAN["bootstrap_seed"]==CFG["bootstrap_seed"]
    assert PLAN["bootstrap_replicates"]==CFG["bootstrap_draws"]
    assert set(x["name"] for x in run["panels"]) == set(NAMES)
    tests = OUT/"audit/pre_gate_pytest.txt"
    assert "[100%]" in tests.read_text() and "."*40 in tests.read_text() and "FAILED" not in tests.read_text()
    root = REL/"panels"
    for item in run["panels"]:
        file = item["name"]+".npz"
        assert item["supervision_sha256"] == digest(OUT/"supervision"/file)
        assert item["repeat_sha256"] == digest(REL/"repeat"/file)
    detail = pd.concat([pd.read_csv(root/(name+"_details.csv")) for name in NAMES],ignore_index=True)
    assert len(detail)==8000 and not detail.duplicated(INDEX).any()
    write_csv(REL/"diagnostics.csv",detail)
    high = pd.concat([pd.read_csv(f) for f in sorted(root.glob("*_high.csv"))],ignore_index=True)
    write_csv(REL/"high_weight_errors.csv",high)
    frame = pd.concat([pd.read_csv(root/(name+".csv.gz")) for name in NAMES],ignore_index=True)
    assert len(frame)==8000*7*18 and not frame.duplicated([*INDEX,"method","view","scope"]).any()
    native = frame[frame["view"]=="native"]
    common = frame[(frame["view"]=="common") | frame.method.isin(FULL)]
    rag = native[native.method==RAG]
    assert len(high)==rag[rag.scope=="all"].high_errors.sum()
    assert rag[rag.scope=="Near-tie"].n_triplets.eq(42).all()
    assert rag.loc[rag.scope.isin(["Near-tie","all"]),["triplet_coverage","ess"]].notna().all().all()
    for tag,keys in [("summary",[]),("by_mechanism",["mechanism"]),("by_budget",["M","R"]),
                     ("by_dimension",["dimension"]),("by_mechanism_budget",["mechanism","M","R"])]:
        write_csv(REL/(tag+".csv"),aggregate(native,keys))
    write_csv(REL/"common_label.csv",aggregate(common))
    keys = ["scope","method"]
    metrics = ["auroc","auprc","aurc","spearman","ess","ess_fraction","triplet_coverage",
               "error_rate","weighted_error","nonzero_fraction"]
    seed = native.groupby([*keys,"data_seed"])[metrics].mean().reset_index()
    write_csv(STATS/"by_seed.csv",seed)
    rows = [dict(scope=scope,method=name,metric=m,**interval(df[m]))
            for (scope,name),df in seed.groupby(keys) for m in metrics]
    write_csv(STATS/"intervals.csv",pd.DataFrame(rows))
    effects, paired = contrasts(native, common)
    write_csv(STATS/"effects.csv",effects)
    write_csv(STATS/"paired_seed_effects.csv",paired)
    primary = effects[effects.family=="gate"]
    passed = (len(primary)==4 and (primary.n_seeds==20).all() and
              (primary.improved>=GATE["min_improving_seeds"]).all() and
              (primary.low>0).all() and (primary.p_holm<GATE["holm_alpha"]).all())
    print(effects[effects.scope=="all"].to_string(index=False))
    print(primary.to_string(index=False))
    print("Gate A",passed)
    write_json(STATS/"gate_a.json",dict(passed=bool(passed),git_sha=git("rev-parse","HEAD"),
        completed=utc(),split_hash=run["split_hash"],config_sha=digest(SPEC),sources=signature(),
        validation_sha=digest(REL/"validation.json"),tests_sha=digest(tests),
        primary=primary.to_dict("records"),tests=40,controls=GATE["secondary"],
        data_seeds=run["data_seeds"],training_seeds=[],effects_sha=digest(STATS/"effects.csv")))


if __name__ == "__main__":
    main()
