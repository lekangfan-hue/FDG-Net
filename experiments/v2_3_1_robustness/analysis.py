"""Paired-seed analysis of EM, reference and scoring-budget perturbations."""

import argparse
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.special import rel_entr

from fdgnet.mc_pos.calibration import probability_metrics
from fdgnet.mc_pos.soft_ordinal import half_vote
from experiments.v2_3_finite_sample_geometry.analysis import SeedIntervals, adjusted, effects
from experiments.v2_3_finite_sample_geometry.estimation import margins, votes_and_scores
from experiments.v2_3_finite_sample_geometry.metrics import BUCKETS, _acc, _tau, classify_reference
from .common import ALLOCATIONS, METHODS, OLD, OLD_CONFIG, OUT, SLOPE, destination, guard, metadata, panels
from .oracle import distances


METRICS = ["distance_bias", "distance_variance", "distance_mse", "pairwise_accuracy", "kendall"]
RANKING = ["pairwise_accuracy", "pairwise_error", "kendall", "brier_score", "ece"]
SEED = "data_seed"
SETTINGS = ["M", "R"]
STRATA = [([], "macro"), (["mechanism"], "family"), (["dimension"], "dimension"),
          (["mechanism", "dimension"], "family_dimension")]


def exact_archives(stage):
    entries = list(panels())
    if len(list((OUT / stage / "panels").glob("*.npz"))) != len(entries):
        raise RuntimeError(f"Incomplete {stage} raw archive")
    return entries


def write_frame(frame, stage, name, *, compressed=False):
    path = OUT / stage / (name + (".csv.gz" if compressed else ".csv"))
    tmp = path.with_name(path.name + ".pending")
    frame.to_csv(tmp, index=False, compression={"method": "gzip", "compresslevel": 5, "mtime": 0}
                 if compressed else None)
    tmp.replace(path)


def stable_gaps(base, target, streams):
    return classify_reference(target, streams, base["triplet_left"], base["triplet_right"],
                              OLD_CONFIG["reference"]["stable_gap_multiple"])


def distance_scores(d, target, truth, left, right):
    if not len(d):
        return dict.fromkeys(METRICS, np.nan)
    residual = d - target
    return dict(distance_bias=float(residual.mean()), distance_variance=float(d.var(axis=(0, 1)).mean()),
                distance_mse=float(np.square(residual).mean()),
                pairwise_accuracy=_acc(half_vote(margins(d, left, right)), truth),
                kendall=_tau(d.reshape(-1, len(target)), target))


def compare_model(df, scenario, metric_names, stage, name=None):
    ci = SeedIntervals(OLD_CONFIG)
    rows = []
    for label, frame in df.groupby(scenario, sort=True):
        factor_strata = STRATA
        if "gap" in frame:
            factor_strata = [(["gap", *columns], scope + "_gap") for columns, scope in factor_strata[:-1]]
        for columns, scope in factor_strata:
            rows.extend(effects(frame, columns, metric_names, scope, ci, OLD_CONFIG, ranking_method=str(label)))
    result = adjusted(rows, ["scope", "method"])
    write_frame(result, stage, name or f"{scenario}_effects")
    return result


def em_analysis():
    rows, weights, gaps = [], [], []
    tol = OLD_CONFIG["EM"]["tolerance"]
    for path in exact_archives("em"):
        ident = metadata(path)
        new_file = destination("em", path)
        settings = json.loads(new_file.with_suffix(".json").read_text())["variants"]
        with np.load(path) as b, np.load(new_file) as e:
            base = {k: b[k] for k in ("reference_distance", "distance", "em_last_change", "fitted_weights",
                                      "triplet_left", "triplet_right", "reference_streams")}
            target, left, right = (base[k] for k in ("reference_distance", "triplet_left", "triplet_right"))
            true_gap, _, buckets = stable_gaps(base, target, base["reference_streams"])
            truth = half_vote(true_gap)
            for variant, cfg in settings.items():
                weight, change = e[f"{variant}_weights"], e[f"{variant}_residual"]
                old_w, old_c = base["fitted_weights"], base["em_last_change"]
                pivot = (weight + old_w)/2
                js = .5 * (rel_entr(weight,pivot)+rel_entr(old_w,pivot)).sum(axis=-1)
                for idx, m in enumerate(OLD_CONFIG["M"]):
                    same = cfg["stored_distances"][idx]
                    values = e[same] if same != "baseline" else None
                    mask = ((change[idx] <= tol) & (old_c[idx] <= tol)).all(axis=0)
                    weights.append(dict(**ident, M=m, variant=variant, convergence_rate=(change[idx] <= tol).mean(),
                                        baseline_convergence_rate=(old_c[idx] <= tol).mean(), shared_B=int(mask.sum()),
                                        L1=np.abs(weight[idx] - old_w[idx]).sum(axis=-1).mean(),
                                        JS=js[idx].mean(), mean_residual=change[idx].mean(), max_residual=change[idx].max()))
                    for j, r in enumerate(OLD_CONFIG["R"]):
                        control = base["distance"][idx*len(OLD_CONFIG["R"])+j]
                        alt = control if values is None else values[j]
                        identity = dict(**ident, M=m, R=r, variant=variant)
                        for scope, comp, test in (("all", control, alt), ("co_converged", control[mask], alt[mask])):
                            scores = distance_scores(test, target, truth, left, right)
                            original = distance_scores(comp, target, truth, left, right)
                            rows.append(dict(**identity, scope=scope, B=len(test), **scores,
                                             **{f"base_{k}": v for k,v in original.items()},
                                             **{f"delta_{k}": scores[k]-v for k,v in original.items()}))
                        pred, orig = half_vote(margins(alt, left, right)), half_vote(margins(control, left, right))
                        for bucket, gap in enumerate(BUCKETS):
                            subset = buckets == bucket
                            score, before = _acc(pred[...,subset], truth[subset]), _acc(orig[...,subset], truth[subset])
                            gaps.append(dict(**identity, gap=gap, pairwise_accuracy=score, delta_pairwise_accuracy=score-before))
    data = pd.DataFrame(rows)
    weight_frame, gap_frame = pd.DataFrame(weights), pd.DataFrame(gaps)
    write_frame(data, "em", "distance_by_seed", compressed=True)
    write_frame(weight_frame, "em", "convergence_by_seed")
    write_frame(gap_frame, "em", "gap_by_seed", compressed=True)
    all_rows = data.loc[data.scope == "all"]
    compare_model(all_rows, "variant", [*METRICS, *(f"delta_{k}" for k in METRICS)], "em")
    compare_model(gap_frame, "variant", ["pairwise_accuracy", "delta_pairwise_accuracy"], "em", "gap_effects")
    compare_model(data.loc[data.scope == "co_converged"], "variant",
                  [*METRICS, *(f"delta_{k}" for k in METRICS)], "em", "co_converged_effects")


def new_references(path, original):
    info = json.loads(path.with_suffix(".json").read_text())
    with np.load(path) as raw:
        if info["deterministic"]:
            for idx, q in enumerate(raw["levels"]):
                a = distances(raw["reference_squared"][idx])
                b = original if not idx else distances(raw["reference_squared"][idx-1])
                yield f"Q{q}", a, np.stack((a,b))
        else:
            blocks = raw["block_squared"]
            for n in raw["levels"]:
                mean = blocks[:, :n//int(raw["block_size"])].mean(axis=1)
                yield f"N{n}", distances(mean.mean(axis=0)), distances(mean)


def oracle_analysis():
    rows, effects_rows, status = [], [], []
    for path in exact_archives("oracle"):
        ident = metadata(path)
        target_file = destination("oracle", path)
        record = json.loads(target_file.with_suffix(".json").read_text())
        for details in record["attempts"]:
            status.append(dict(**ident, deterministic=record["deterministic"], **details))
        with np.load(path) as base:
            original = base["reference_distance"]
            left, right = base["triplet_left"], base["triplet_right"]
            d = base["distance"]
            control = ("V2.3", original, base["reference_streams"])
        references = [control, *new_references(target_file, original)]
        _, last, stream = references[-1]
        lastgap, stable, lastbins = stable_gaps(dict(triplet_left=left,triplet_right=right), last, stream)
        target_vote = half_vote(lastgap)
        voters = half_vote(margins(d, left, right))
        previous = original
        for label, ref, streams in references:
            gap, _, bins = stable_gaps(dict(triplet_left=left,triplet_right=right), ref, streams)
            outcomes = half_vote(gap)
            for name, selector in (("all", np.ones(len(stable), dtype=bool)), ("stable", stable),
                                   ("stable_near", stable & (lastbins==0))):
                if not selector.any():
                    continue
                accuracy = _acc(voters[..., selector], outcomes[selector])
                high_accuracy = _acc(voters[..., selector], target_vote[selector])
                rows.append(dict(**ident, level=label, scope=name, support=int(selector.sum()),
                                 highest_level=references[-1][0], rank_flip=float((outcomes[selector]!=target_vote[selector]).mean()),
                                 near_migration=float((bins[selector][lastbins[selector]==0]!=0).mean())
                                 if np.any(lastbins[selector]==0) else np.nan,
                                 small_migration=float((bins[selector][lastbins[selector]==1]!=1).mean())
                                 if np.any(lastbins[selector]==1) else np.nan,
                                 pairwise_accuracy=accuracy, near_error=1-accuracy if name=="stable_near" else
                                 1-_acc(voters[...,selector & (lastbins==0)], outcomes[selector & (lastbins==0)])
                                 if np.any(selector & (lastbins==0)) else np.nan,
                                 delta_accuracy_from_highest=accuracy-high_accuracy,
                                 distance_abs_difference=float(np.abs(ref-last).mean()),
                                 distance_relative_difference=float(np.abs(ref-last).mean()/max(last.mean(),1e-12)),
                                 adjacent_absolute_difference=float(np.abs(ref-previous).mean())))
            previous = ref
        for ci, (m,r) in enumerate(ALLOCATIONS):
            clear = dict(**ident, M=int(m), R=int(r))
            for label, ref, criterion in (("V2.3", original, half_vote(margins(original,left,right))),
                                          ("refined", last, target_vote)):
                scores = distance_scores(d[ci], ref, criterion, left, right)
                effects_rows.append(dict(**clear, level=label, gap="all", **scores))
                for j, name in enumerate(BUCKETS):
                    select = lastbins==j
                    effects_rows.append(dict(**clear, level=label, gap=name,
                                             pairwise_accuracy=_acc(voters[ci][...,select], criterion[select])))
    details, diagnostics, distance = pd.DataFrame(status), pd.DataFrame(rows), pd.DataFrame(effects_rows)
    write_frame(details, "oracle", "reference_attempts")
    write_frame(diagnostics, "oracle", "reference_by_seed")
    write_frame(distance, "oracle", "ranking_by_seed", compressed=True)
    compare_model(distance.loc[distance.gap != "all"], "level", ["pairwise_accuracy"], "oracle", "gap_effects")
    compare_model(distance.loc[distance.gap == "all"].drop(columns="gap"), "level", METRICS, "oracle")
    ci = SeedIntervals(OLD_CONFIG)
    summary = []
    columns = ["rank_flip", "near_migration", "small_migration", "pairwise_accuracy", "near_error",
               "delta_accuracy_from_highest", "distance_abs_difference", "distance_relative_difference",
               "adjacent_absolute_difference"]
    for labels, group in diagnostics.groupby(["mechanism","level","scope"]):
        for metric in columns:
            arr = group.groupby(SEED)[metric].mean()
            summary.append(dict(zip(["mechanism","level","scope"], labels), metric=metric,
                                **ci.summary(arr, test=(metric=="delta_accuracy_from_highest"))))
    write_frame(adjusted(summary, ["scope", "metric"]), "oracle", "reference_intervals")


def rank_scores(p, target, holdout, gaps):
    accuracy = _acc(p, target)
    return dict(pairwise_accuracy=accuracy, pairwise_error=1-accuracy, kendall=_tau(p, gaps),
                **probability_metrics(p.ravel(), holdout.reshape(1,-1), OLD_CONFIG["ranking"]["probability_bins"]))


def budget_analysis():
    rows = []
    for path in exact_archives("budget"):
        ident = metadata(path)
        new_file = destination("budget", path)
        with np.load(path) as b, np.load(new_file) as x:
            effects_needed = ("distance", "reference_distance", "reference_streams", "triplet_left", "triplet_right", "hard_pooled")
            base = {k: b[k] for k in effects_needed}
            alternatives = {k: x[k] for k in ("hard_B", "hard_C")}
        left, right = base["triplet_left"], base["triplet_right"]
        true, _, labels = stable_gaps(base, base["reference_distance"], base["reference_streams"])
        target = half_vote(true)
        for i, (m,r) in enumerate(ALLOCATIONS):
            deltas = margins(base["distance"][i], left, right)
            holdout = half_vote(deltas[:,OLD_CONFIG["vote_clouds"]])
            a = votes_and_scores(deltas, margins(base["hard_pooled"][i],left,right), OLD_CONFIG, SLOPE)
            cases = [("A", method, p) for method, p in a.items()]
            cases += [(mode, "Hard Ranking", half_vote(margins(alternatives[f"hard_{mode}"][i],left,right))) for mode in ("B","C")]
            clear = dict(**ident, M=int(m), R=int(r))
            for protocol, method, probabilities in cases:
                for gap, mask in (("all", np.ones(len(target),dtype=bool)), *[(g,labels==j) for j,g in enumerate(BUCKETS)]):
                    result = rank_scores(probabilities[:,mask], target[mask], holdout[:,mask], true[mask])
                    rows.append(dict(**clear, protocol=protocol, method=method, gap=gap, **result))
    frame = pd.DataFrame(rows)
    write_frame(frame, "budget", "ranking_by_seed", compressed=True)
    ci = SeedIntervals(OLD_CONFIG)
    rows, tables = [], []
    shared = frame[(frame.protocol=="A") & (frame.method!="Hard Ranking")]
    for protocol in ("A","B","C"):
        hard = frame[(frame.protocol==protocol) & (frame.method=="Hard Ranking")]
        for metric in RANKING:
            combined = pd.concat([hard,shared])
            for tags, group in combined.groupby(["gap","M","R","method"]):
                tables.append(dict(protocol=protocol, metric=metric, **dict(zip(["gap","M","R","method"],tags)),
                                   **ci.summary(group.groupby(SEED)[metric].mean())))
            for columns, scope in [(["gap"],"macro"), (["gap","mechanism"],"family"), (["gap","dimension"],"dimension")]:
                for labels, group in combined.groupby(columns[0] if len(columns)==1 else columns):
                    labels = (labels,) if not isinstance(labels, tuple) else labels
                    per_seed = group.groupby([SEED,*SETTINGS,"method"])[metric].mean().unstack("method")
                    for (m,r), cell in per_seed.groupby(level=SETTINGS):
                        for a, b in combinations(METHODS, 2):
                            delta = cell[a] - cell[b]
                            rows.append(dict(protocol=protocol, M=m, R=r, scope=scope, metric=metric, method=a, comparator=b,
                                             **dict(zip(columns,labels)), **ci.summary(delta,test=True)))
    write_frame(adjusted(rows, ["protocol","scope","metric"]), "budget", "paired_contrasts")
    write_frame(pd.DataFrame(tables), "budget", "budget_intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("em", "oracle", "budget"))
    option = parser.parse_args().stage
    guard()
    {"em": em_analysis, "oracle": oracle_analysis, "budget": budget_analysis}[option]()
