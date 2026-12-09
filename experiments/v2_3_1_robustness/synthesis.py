"""Export direct paired differences and fixed-axis checks for the synthesis report."""

from itertools import combinations
import json

import numpy as np
import pandas as pd

from fdgnet.mc_pos.soft_ordinal import half_vote
from experiments.v2_3_finite_sample_geometry.analysis import SeedIntervals, adjusted, effects
from experiments.v2_3_finite_sample_geometry.estimation import margins, votes_and_scores
from experiments.v2_3_finite_sample_geometry.metrics import BUCKETS, _acc
from .analysis import METRICS, RANKING, SEED, SETTINGS, STRATA, new_references, stable_gaps, write_frame
from .common import ALLOCATIONS, METHODS, OLD_CONFIG, OUT, SLOPE, destination, guard, metadata, panels


def scopes(frame, stratified):
    for cols, scope in stratified:
        if not cols:
            yield {}, scope, frame
            continue
        for keys, part in frame.groupby(cols[0] if len(cols)==1 else cols):
            yield dict(zip(cols, keys if isinstance(keys,tuple) else (keys,))), scope, part


def axis(rowset, variant_column, metrics, stage, ci):
    rows = []
    for key, scope, part in scopes(rowset, STRATA):
        for variant, frame in part.groupby(variant_column):
            for variable, fixed in (("M","R"), ("R","M")):
                low, high, control = min(OLD_CONFIG[variable]), max(OLD_CONFIG[variable]), max(OLD_CONFIG[fixed])
                subset = frame.loc[frame[fixed] == control]
                for metric in metrics:
                    seeds = subset.groupby([SEED,variable])[metric].mean().unstack(variable)
                    rows.append(dict(variant=variant, scope=scope, axis=variable, metric=metric, **key,
                                     low_mean=seeds[low].mean(), high_mean=seeds[high].mean(),
                                     **ci.summary(seeds[high]-seeds[low], test=True)))
    write_frame(adjusted(rows,["scope","variant","axis"]), stage, "axis_contrasts")


def em(ci):
    values = pd.read_csv(OUT/"em/distance_by_seed.csv.gz")
    values = values.loc[values.scope=="all"]
    v = values.loc[values.variant=="cap300"].copy()
    v["variant"] = "V2.3"
    for metric in METRICS:
        v[metric] = v[f"base_{metric}"]
    axis(pd.concat([v,values]), "variant", METRICS, "em", ci)
    numbers = pd.read_csv(OUT/"em/convergence_by_seed.csv")
    results = []
    for tags, level, sub in scopes(numbers, [*STRATA, (["M"],"M"), (["M","mechanism"],"M_by_family")]):
        for variant, group in sub.groupby("variant"):
            for measure in ["convergence_rate","L1","JS","mean_residual","max_residual","shared_B"]:
                results.append(dict(**tags, scope=level, variant=variant, metric=measure,
                                    **ci.summary(group.groupby(SEED)[measure].mean())))
    write_frame(pd.DataFrame(results), "em", "convergence_intervals")


def oracle(ci):
    data = pd.read_csv(OUT/"oracle/ranking_by_seed.csv.gz")
    axis(data.loc[data.gap=="all"], "level", METRICS, "oracle", ci)
    rows = []
    for key, scope, frame in scopes(data, [(["gap"],"macro"), (["gap","mechanism"],"family"), (["gap","dimension"],"dimension")]):
        for metric in METRICS if key["gap"]=="all" else ["pairwise_accuracy"]:
            seeds = frame.groupby([SEED,*SETTINGS,"level"])[metric].mean().unstack("level")
            for (m,r), budget in seeds.groupby(level=SETTINGS):
                rows.append(dict(**key, scope=scope, M=m, R=r, metric=metric,
                                 **ci.summary(budget["refined"]-budget["V2.3"],test=True)))
    write_frame(adjusted(rows,["scope","metric"]), "oracle", "refined_paired_contrasts")
    keys = ["mechanism","dimension",SEED,*SETTINGS,"gap"]
    original = data.loc[data.level=="V2.3"].set_index(keys)[METRICS]
    refined = data.loc[data.level=="refined"].set_index(keys)[METRICS]
    delta = (refined - original).reset_index()
    fit_rows = []
    for scope, part, metric, stratum in (
        ("all",delta.loc[delta.gap=="all"],METRICS,STRATA),
        ("gap",delta.loc[delta.gap!="all"],["pairwise_accuracy"],[(["gap",*k],s) for k,s in STRATA]),
    ):
        for keys, level in stratum:
            fit_rows.extend(effects(part,keys,metric,f"{scope}_{level}",ci,OLD_CONFIG,ranking_method="refined_minus_V2.3"))
    write_frame(adjusted(fit_rows,["scope","method"]), "oracle", "refined_minus_baseline_effects")
    highest_budget_subsets(ci)


def highest_budget_subsets(ci):
    rows = []
    for path in panels():
        with np.load(path) as base:
            original = base["reference_distance"]
            left,right = base["triplet_left"],base["triplet_right"]
            highest = half_vote(margins(base["distance"][-1],left,right))
        _, refined, streams = list(new_references(destination("oracle",path),original))[-1]
        g, stable, bins = stable_gaps(dict(triplet_left=left,triplet_right=right),refined,streams)
        old, new = half_vote(margins(original,left,right)),half_vote(g)
        for gap, selected in [("all",np.ones(len(new),dtype=bool)),*[(x,bins==i) for i,x in enumerate(BUCKETS)]]:
            for scope, use in (("all",selected),("stable",selected&stable)):
                if use.any():
                    before = 1-_acc(highest[...,use],old[use])
                    after = 1-_acc(highest[...,use],new[use])
                    rows.append(dict(**metadata(path),gap=gap,scope=scope,triplets=int(use.sum()),
                                     old_error=before,refined_error=after,delta_error=after-before))
    table = pd.DataFrame(rows)
    write_frame(table,"oracle","highest_budget_subsets_by_seed")
    summaries = []
    for cols in (["gap","scope"],["mechanism","gap","scope"]):
        for keys, group in table.groupby(cols):
            for metric in ("old_error","refined_error","delta_error"):
                summaries.append(dict(zip(cols,keys),metric=metric,
                                      **ci.summary(group.groupby(SEED)[metric].mean(),test=(metric=="delta_error"))))
    write_frame(adjusted(summaries,["scope","metric"]),"oracle","highest_budget_subset_intervals")


def budget(ci):
    path = OUT/"budget"
    data = pd.read_csv(path/"ranking_by_seed.csv.gz")
    match = pd.read_json(path/"allocation.json")
    shared = data[(data.protocol=="A") & (data.method!="Hard Ranking")]
    coefficients, contrasts, totals = [], [], []
    for protocol in ("A","B","C"):
        combined = pd.concat([data[(data.protocol==protocol)&(data.method=="Hard Ranking")], shared])
        raw = combined.merge(match[["dimension",*SETTINGS,"match_all_C"]],on=["dimension",*SETTINGS],how="left",
                             validate="many_to_one")
        for method, part in combined.groupby("method"):
            for keys, scope in [(["gap"],"macro"), (["gap","mechanism"],"family"), (["gap","dimension"],"dimension")]:
                coefficients.extend(effects(part,keys,RANKING,scope,ci,OLD_CONFIG,ranking_method=f"{protocol} | {method}"))
        for label, part in (("complete",raw),("within_time_tolerance",raw.loc[raw.match_all_C])):
            if protocol != "C" and label != "complete":
                continue
            for gap, group in part.groupby("gap"):
                for metric in RANKING:
                    matrix = group.groupby([SEED,"method"])[metric].mean().unstack("method")
                    for method in matrix.columns:
                        totals.append(dict(protocol=protocol, scope=label, gap=gap, metric=metric,method=method,
                                           **ci.summary(matrix[method])))
                    for a,b in combinations(METHODS,2):
                        contrasts.append(dict(protocol=protocol, scope=label, gap=gap, metric=metric,
                                              method=a, comparator=b, **ci.summary(matrix[a]-matrix[b],test=True)))
    write_frame(adjusted(coefficients,["scope","method"]), "budget", "protocol_effects")
    write_frame(adjusted(contrasts,["protocol","scope","metric"]), "budget", "macro_paired_contrasts")
    write_frame(pd.DataFrame(totals), "budget", "macro_averages")
    rows = []
    for file in sorted((path/"timings").glob("*.json")):
        for val in json.loads(file.read_text()):
            payload = {k:v for k,v in val.items() if k not in ("call_shapes","formal_seconds","warmup_seconds","gpu_peak_bytes")}
            peak = [p for p in val["gpu_peak_bytes"] if p is not None]
            rows.append(dict(**payload, warmup_total_seconds=sum(val["warmup_seconds"]),
                             peak_gpu_bytes=max(peak,default=None), timing_repeats=len(val["formal_seconds"])))
    write_frame(pd.DataFrame(rows), "budget", "runtime_and_memory")
    time_resolved_by_r(data, match, ci)
    refined_ranking(ci, match)


def time_resolved_by_r(data, match, ci):
    valid = match.loc[match.match_all_C,["dimension",*SETTINGS]]
    selection = data[(data.protocol.eq("C") & data.method.eq(METHODS[0]))
                     | (data.protocol.eq("A") & data.method.ne(METHODS[0]))]
    eligible = selection.merge(valid,on=["dimension",*SETTINGS],validate="many_to_one")
    rows = []
    for (r,gap), group in eligible.groupby(["R","gap"]):
        for metric in RANKING:
            seeds = group.groupby([SEED,"method"])[metric].mean().unstack("method")
            for a,b in combinations(METHODS,2):
                rows.append(dict(R=r,gap=gap,metric=metric,method=a,comparator=b,
                                 mean_a=seeds[a].mean(),mean_b=seeds[b].mean(),
                                 **ci.summary(seeds[a]-seeds[b],test=True)))
    write_frame(adjusted(rows,["metric"]),"budget","time_by_R_contrasts")


def refined_ranking(ci, match):
    """Check whether equal-budget direction differences depend on the V2.3 reference."""
    rows = []
    for path in panels():
        identity = metadata(path)
        with np.load(path) as baseline, np.load(destination("budget",path)) as raw:
            left,right = baseline["triplet_left"], baseline["triplet_right"]
            ref = baseline["reference_distance"]
            cloud_gaps = margins(baseline["distance"],left,right)
            old_hard = margins(baseline["hard_pooled"],left,right)
            new_hard = {mode: half_vote(margins(raw[f"hard_{mode}"],left,right)) for mode in ("B","C")}
        _, target, streams = list(new_references(destination("oracle",path),ref))[-1]
        true, stable, buckets = stable_gaps(dict(triplet_left=left,triplet_right=right),target,streams)
        vote = half_vote(true)
        for idx,(m,r) in enumerate(ALLOCATIONS):
            old = votes_and_scores(cloud_gaps[idx],old_hard[idx],OLD_CONFIG,SLOPE)
            selections = (("all", np.ones(len(vote),dtype=bool)), ("stable_near",stable & (buckets==0)),
                          *((name,buckets==j) for j,name in enumerate(BUCKETS)))
            for protocol in ("A","B","C"):
                hard = old[METHODS[0]] if protocol=="A" else new_hard[protocol][idx]
                for name, keep in selections:
                    for method in METHODS[1:]:
                        delta = (_acc(hard[:,keep],vote[keep]) - _acc(old[method][:,keep],vote[keep])
                                 if keep.any() else np.nan)
                        rows.append(dict(**identity,M=m,R=r,protocol=protocol,gap=name,comparator=method,delta=delta))
    result = pd.DataFrame(rows).merge(match[["dimension",*SETTINGS,"match_all_C"]],
                                     on=["dimension",*SETTINGS], validate="many_to_one")
    write_frame(result,"budget","refined_direction_by_seed",compressed=True)
    stats = []
    for label, sample in (("complete",result), ("within_time_tolerance",result.loc[(result.protocol=="C")&result.match_all_C])):
        for (mode,gap,method), group in sample.groupby(["protocol","gap","comparator"]):
            stats.append(dict(protocol=mode, gap=gap, comparator=method, scope=label,
                              **ci.summary(group.groupby(SEED).delta.mean(),test=True)))
    write_frame(adjusted(stats,["protocol","scope"]),"budget","refined_direction_contrasts")


if __name__ == "__main__":
    guard()
    intervals = SeedIntervals(OLD_CONFIG)
    em(intervals)
    oracle(intervals)
    budget(intervals)
