"""Recompute held-out metrics and infer paired effects over independent data replications."""
import json
import numpy as np
import pandas as pd

from experiments.rag_net_v1.common import digest, git, utc, write_csv, write_json
from experiments.rag_net_v1.evaluate import metrics
from experiments.rag_net_v1.train import GATE
from experiments.v2_3_2_theory_validation.statistical_tests import interval, adjust, PLAN as BOOT
from .design import DEST, METHODS, PILOT, PLAN, SEEDS, SPEC, fingerprint
from .run import check_runs


PRIMARY = PLAN["primary_metric"]
METRICS = [PRIMARY,"within_condition_spearman","kendall_tau","stable_pairwise_accuracy",
           "near_tie_error","stable_near_tie_error","small_gap_error","medium_gap_error","large_gap_error"]


def read_runs():
    run_frames, scores, reference, recs, supervision = [], [], [], [], []
    keys, hashes, roots = set(), set(), set()
    for seed in SEEDS:
        path = DEST/"replicates"/str(seed)
        record = json.loads((path/"run.json").read_text())
        assert record["complete"] and record["data_replication"]==seed and not record["pilot"]
        assert record["sources"]==fingerprint() and record["gate_sha"]==digest(GATE)
        assert record["config_sha"]==digest(SPEC)
        assert record["split_hash"] not in hashes and record["em_failures"]==0
        hashes.add(record["split_hash"])
        group_keys = record["train_keys"]+record["test_keys"]
        assert len(set(map(tuple,group_keys)))==len(group_keys)
        assert keys.isdisjoint(map(tuple,group_keys))
        keys.update(map(tuple,group_keys))
        for rel, checksum in record["files"].items():
            assert digest(path/rel)==checksum
        with np.load(path/"train.npz") as train:
            group_roots = set(np.ravel(train["history_roots"])) | set(np.ravel(train["future_roots"]))
            assert roots.isdisjoint(group_roots)
            assert not set(train.files)&{"reference","oracle_gap","stable","bins","oracle_weights"}
            roots.update(group_roots)
            # These diagnostics describe the training support without consulting a reference.
            u = train["U-Hard_y"][:,0]
            v = train["V-Hard_y"][:,0]
            for name in METHODS:
                weights = train[name+"_w"].sum(axis=1)
                coverage = (weights>0).mean(axis=1)
                ess = np.divide(weights.sum(axis=1)**2, (weights**2).sum(axis=1),
                                out=np.zeros(len(weights)), where=coverage>0)
                supervision.extend(dict(data_replication=seed,mechanism=key[0],panel_seed=int(key[2]),
                                        method=name,ess=ess[i],coverage=coverage[i],
                                        u_v_disagreement=(u[i]!=v[i]).mean())
                                   for i,key in enumerate(train["keys"]))
        runs = pd.read_csv(path/"runs.csv")
        check_runs(runs,record["budget"])
        assert runs.train_sha.eq(record["files"]["train.npz"]).all()
        assert runs.split_hash.eq(record["split_hash"]).all()
        assert runs.data_replication.eq(seed).all()
        actual = []
        with np.load(path/"reference.npz") as target, np.load(path/"embeddings.npz") as embeddings:
            for rec in runs.itertuples():
                vector = embeddings[f"{rec.method}_{rec.model_seed}"]
                actual.extend(dict(data_replication=seed,method=rec.method,model_seed=rec.model_seed,**r)
                              for r in metrics(vector,target))
        result = pd.read_csv(path/"panel_metrics.csv")
        pd.testing.assert_frame_equal(pd.DataFrame(actual),result,atol=1e-12,rtol=1e-12)
        assert result.groupby(["method","model_seed","mechanism"]).size().eq(4).all()
        ref = pd.DataFrame(json.loads((path/"reference.json").read_text()))
        assert (~ref.passed).sum()==record["reference_failures"]
        run_frames.append(runs)
        scores.append(result)
        reference.append(ref.assign(data_replication=seed))
        recs.append(record)
    return (pd.concat(run_frames,ignore_index=True),pd.concat(scores,ignore_index=True),
            pd.concat(reference,ignore_index=True),recs,len(roots),pd.DataFrame(supervision))


def audit_code(recs):
    """Allow report commits during training only if all training sources are unchanged."""
    pilot = json.loads((DEST/"pilot"/str(PILOT)/"run.json").read_text())
    freeze = pilot["commit"]
    assert pilot["sources"]==fingerprint()
    code = ["configs","fdgnet","experiments/rag_net_v1","experiments/v2_3_finite_sample_geometry",
            "experiments/v2_3_1_robustness","experiments/v2_3_2_theory_validation",
            "experiments/rag_net_phase5/design.py","experiments/rag_net_phase5/run.py"]
    heads = sorted({r["commit"] for r in recs})
    for head in heads:
        assert not git("diff","--name-only",freeze,head,"--",*code)
    assert not git("diff","--name-only",freeze,"--",*code)
    return freeze,heads


def seed_means(scores, strata=()):
    """Average model repeats per panel and equal-weight mechanisms within replications."""
    panel = scores.groupby(["data_replication","mechanism","data_seed","method"])[METRICS].mean()
    mechanism = panel.groupby(level=["data_replication","mechanism","method"]).mean()
    return mechanism.groupby(level=["data_replication","method",*strata]).mean().reset_index()


def deltas(macro):
    comparisons = {}
    for family,pairs in PLAN["primary_comparisons"].items():
        for a,b in pairs:
            comparisons.setdefault((a,b),[]).append(family)
    for a,b in PLAN["diagnostic_comparisons"]:
        comparisons[a,b] = []
    rows, seed_rows = [], []
    for (a,b),groups in comparisons.items():
        for metric in METRICS:
            means = macro.pivot(index="data_replication",columns="method",values=metric)
            values = (means[a]-means[b]).dropna()
            if metric.endswith("_error"):
                values = -values
            primary = bool(groups) and metric==PRIMARY
            family = "primary" if primary else ("diagnostic_primary" if metric==PRIMARY else metric)
            labels = dict(method=a,control=b,metric=metric,ablation="/".join(groups) or "diagnostic",
                          family=family)
            rows.append(dict(**labels,method_mean=means.loc[values.index,a].mean(),
                             control_mean=means.loc[values.index,b].mean(),
                             positive=int((values>0).sum()),**interval(values,test=True)))
            seed_rows.extend(dict(**labels,data_replication=int(i),benefit=v) for i,v in values.items())
    means = macro.pivot(index="data_replication",columns="method",values=PRIMARY)
    interaction = (means["RAG-Net"]-means["U-Hard"])-(means["V-RAG"]-means["V-Hard"])
    rows.append(dict(method="U × RAG",control="V interaction",metric=PRIMARY,
                     ablation="A1 interaction",family="diagnostic_primary",
                     positive=int((interaction>0).sum()),**interval(interaction,test=True)))
    seed_rows.extend(dict(method="U × RAG",control="V interaction",metric=PRIMARY,ablation="A1 interaction",
                         family="diagnostic_primary",data_replication=int(i),benefit=v)
                     for i,v in interaction.items())
    return adjust(pd.DataFrame(rows),["family"]),pd.DataFrame(seed_rows)


def gates(effects):
    table = effects[(effects.metric==PRIMARY) & (effects.method=="RAG-Net")].set_index("control")
    def supported(name):
        r = table.loc[name]
        return bool(r.n_seeds==len(SEEDS) and r.low>0 and r.p_holm<PLAN["alpha"])
    gain = supported("U-Hard")
    primary_controls = ("U-Gap","U-Cantelli","U-Agreement","U-Shuffled")
    return dict(gate_B_primary_support=gain,
                gate_C_primary_support=gain and all(map(supported,primary_controls)),
                supported_vs={b:supported(b) for b in ("U-Hard",*primary_controls,"U-Gap-Agreement")},
                attribution_requires_local_error_review=True,
                gate_D="not_evaluated")


def main():
    assert BOOT["bootstrap_seed"]==PLAN["bootstrap_seed"] and BOOT["bootstrap_replicates"]==PLAN["bootstrap_draws"]
    runs, scores, reference, recs, roots, supervision = read_runs()
    freeze,heads = audit_code(recs)
    macro = seed_means(scores)
    per_mechanism = seed_means(scores,("mechanism",))
    passed = seed_means(scores[scores.reference_passed])
    effects, paired = deltas(macro)
    sensitivity, _ = deltas(passed)
    metrics = macro.groupby("method")[METRICS].mean()
    efficiency = runs.groupby("method")[["ess","coverage","parameters","updates","skipped"]].mean()
    summary = metrics.join(efficiency).loc[list(METHODS)].reset_index()
    observed = [("summary",summary),("by_replication",macro),("by_mechanism_replication",per_mechanism),
                ("by_mechanism",per_mechanism.groupby(["mechanism","method"])[METRICS].mean().reset_index()),
                ("effects",effects),("paired_seed_effects",paired),("reference_pass_sensitivity",sensitivity),
                ("runs",runs),("panel_metrics",scores),("reference_diagnostics",reference.drop(columns="attempts")),
                ("train_support",supervision)]
    for name,frame in observed:
        write_csv(DEST/(name+".csv"),frame)
    manifest = dict(complete=True,generated=utc(),analysis_commit=git("rev-parse","HEAD"),
        training_commit=freeze,run_completion_heads=heads,source_hashes=fingerprint(),
        gate_a_sha256=digest(GATE),config_sha256=digest(SPEC),data_replications=list(SEEDS),
        training_model_seeds=PLAN["model_seeds"],budgets=recs[0]["budget"],unique_sampling_roots=roots,
        runs=len(runs),test_panels=len(reference),reference_failures=int((~reference.passed).sum()),
        em_fits=sum(r["em_fits"] for r in recs),max_em_steps=max(r["em_max_steps"] for r in recs),
        replicate_run_sha256={str(r["data_replication"]):digest(DEST/"replicates"/str(r["data_replication"])/"run.json")
                              for r in recs},gates=gates(effects),
        summary_files={name+".csv":digest(DEST/(name+".csv")) for name,_ in observed})
    write_json(DEST/"manifest.json",manifest)
    print(summary.to_string(index=False))
    print(effects[effects.metric==PRIMARY].to_string(index=False))


if __name__=="__main__":
    main()
