"""Analyze the frozen M/R grid in the requested order."""
import numpy as np
import pandas as pd

from experiments.v2_3_finite_sample_geometry.estimation import margins
from .common import ALLOC,NAMES,OUT,PLAN,done,old_panel,replay_file,require,write_csv
from .energy_estimators import diameter_components
from .finite_r_bias import bias_rows
from .probability_bounds import bound_values,group_means
from .ranking_error import rounding_counts,subsets,triplet_inputs
from .reference_loader import refined
from .statistical_tests import axes,factorial,summaries
from .tail_analysis import record_conditions,tails
from .variance_decomposition import variance_components,variance_row


def get_panel(name):
    with np.load(old_panel(name)) as arc:
        level,reference,_,stable,bins=refined(name,arc)
        raw={k:arc[k] for k in ("pair_i","pair_j","triplet_left","triplet_right","distance")}
    with np.load(replay_file(name)) as file:
        replay={k:file[k] for k in ("V_raw","within_offdiag","diagonal")}
    return raw,replay,reference,level,stable,bins


def energies(raw,replay,idx,r):
    return diameter_components(replay["V_raw"][idx],replay["within_offdiag"][idx],replay["diagonal"][idx],
                               raw["pair_i"],raw["pair_j"],r)


def decomposition():
    require("reconstruct")
    finite,vu,variance,margin=[],[],[],[]
    folder=OUT/"triplet_components"
    folder.mkdir(exist_ok=True)
    for name,ident in NAMES.items():
        a,fit,target,level,stable,bins=get_panel(name)
        left,right=a["triplet_left"],a["triplet_right"]
        saved=[]
        for idx,(m,r) in enumerate(ALLOC):
            raw_v,root=fit["V_raw"][idx],a["distance"][idx]
            v,u,correction=energies(a,fit,idx,r)
            identity=dict(**ident,M=m,R=r,reference_level=level)
            bf,bv=bias_rows(v,u,correction,target,left,right,identity)
            finite.append(bf)
            vu.append(dict(**bv,**rounding_counts(raw_v,v,root,left,right)))
            truth,orient,gv,_,ranking=triplet_inputs(v,root,target,left,right)
            gu=margins(u,left,right)
            mu=(gv*orient).mean(axis=(0,1))
            variance.append(variance_row(gv,gu,root,target,ranking,mu,identity))
            hist,fut,tot,_,_=variance_components(gv)
            uh,uf,ut,_,_=variance_components(gu)
            b_h=(gu*orient).mean(axis=(0,1))-np.abs(truth)
            b_r=(margins(correction,left,right)*orient).mean(axis=(0,1))
            balance=mu-(np.abs(truth)+b_h+b_r)
            if np.abs(balance).max()>1e-11:
                raise RuntimeError(f"{name} has an incorrect oriented margin decomposition")
            saved.append(np.stack((mu,b_h,b_r,hist,fut,tot,uh,uf,ut)))
            details=dict(abs_true_gap=np.abs(truth),effective_margin=mu,history_margin_bias=b_h,future_R_margin_bias=b_r,
                         history_variance=hist,future_variance=fut,total_variance=tot,U_history_variance=uh,
                         mean_negative_history=hist<0,ranking_error=ranking.mean(axis=(0,1)),
                         effective_margin_nonpositive=mu<=0)
            for bucket,scope,keep in subsets(stable,bins):
                if keep.any():
                    margin.append(dict(**identity,gap=bucket,scope=scope,triplets=int(keep.sum()),
                                       **group_means(details,keep)))
        tmp=(folder/name).with_suffix(".pending.npz")
        np.savez_compressed(tmp,components=np.stack(saved),
                           columns=np.asarray(["mu","b_H","b_R","V_H","V_F","V_total","U_H","U_F","U_total"]),
                           true_squared_gap=truth,stable=stable,legacy_gap_bin=bins)
        tmp.replace((folder/name).with_suffix(".npz"))
    for filename,rows in (("finite_R_bias",finite),("energy_v_u_comparison",vu),
                          ("variance_decomposition",variance),("effective_margin",margin)):
        write_csv(OUT/f"{filename}.csv",pd.DataFrame(rows))
    done("decomposition",cells=len(finite))


def bounds():
    require("decomposition")
    # Both the population moment assumption and its scope are checked from the
    # actual Oracle definitions. This file is the acceptance gate for analysis.
    moments=OUT/"moment_assumptions.json"
    record_conditions()
    if not moments.is_file():
        raise RuntimeError("Document the five mathematical moment conditions before fitting probability bounds")
    import json
    evidence=json.loads(moments.read_text())
    if set(evidence)!=set(PLAN["mechanisms"]) or not all(x["finite_second_moment"] for x in evidence.values()):
        raise RuntimeError("The moment acceptance gate did not pass")
    moments_folder=OUT/"triplet_components"
    all_margins=[]
    for name in NAMES:
        with np.load(moments_folder/f"{name}.npz") as data:
            all_margins.extend(np.abs(data["true_squared_gap"]))
    n_bins=PLAN["gap_curve_bins"]
    edges=np.quantile(all_margins,np.linspace(0,1,n_bins+1))
    rows,curve,ties=[],[],[]
    for name,ident in NAMES.items():
        a,fit,target,level,stable,bins=get_panel(name)
        left,right=a["triplet_left"],a["triplet_right"]
        for idx,(m,r) in enumerate(ALLOC):
            v,_,_=energies(a,fit,idx,r)
            truth,orient,gv,_,ranking=triplet_inputs(v,a["distance"][idx],target,left,right)
            non_tie=orient!=0
            criteria=bound_values(gv*orient)
            criteria.update(absolute_true_gap=np.abs(truth),
                            archived_half_error=ranking.mean(axis=(0,1)),
                            raw_weak_error=(margins(fit["V_raw"][idx],left,right)*orient<=0).mean(axis=(0,1)),
                            strict_error=(gv*orient<0).mean(axis=(0,1)))
            identity=dict(**ident,M=m,R=r,reference_level=level)
            ties.append(dict(**identity,real_reference_ties=int((~non_tie).sum())))
            for bucket,scope,k in subsets(stable,bins):
                keep=k&non_tie
                if keep.any():
                    rows.append(dict(**identity,gap=bucket,scope=scope,triplets=int(keep.sum()),
                                     **group_means(criteria,keep)))
            if (m,r)==(128,128):
                for bin_no in range(n_bins):
                    include_right=np.abs(truth)<=edges[bin_no+1] if bin_no==n_bins-1 else np.abs(truth)<edges[bin_no+1]
                    keep=(np.abs(truth)>=edges[bin_no])&include_right&non_tie
                    if keep.any():
                        curve.append(dict(**ident,bin=bin_no,edge_low=edges[bin_no],edge_high=edges[bin_no+1],
                                          triplets=int(keep.sum()),**group_means(criteria,keep)))
    raw=pd.DataFrame(rows)
    write_csv(OUT/"probability_bounds_by_seed.csv",raw)
    metrics=[k for k in raw.columns if k not in KEY_FIELDS]
    summary=summaries(raw,["mechanism","dimension","M","R","gap","scope"],metrics)
    write_csv(OUT/"probability_bounds.csv",summary)
    highest=raw[(raw.M==128)&(raw.R==128)]
    write_csv(OUT/"near_tie_validation_by_seed.csv",highest)
    write_csv(OUT/"near_tie_validation.csv",summaries(highest,["gap","scope"],metrics))
    write_csv(OUT/"reference_ties.csv",pd.DataFrame(ties))
    detail=pd.DataFrame(curve)
    write_csv(OUT/"gap_probability_by_seed.csv",detail)
    to_agg=detail[["data_seed","bin","triplets",*metrics]].copy()
    to_agg[metrics]=to_agg[metrics].mul(to_agg.triplets,axis=0)
    by_seed=to_agg.groupby(["data_seed","bin"]).sum().reset_index()
    by_seed[metrics]=by_seed[metrics].div(by_seed.triplets,axis=0)
    write_csv(OUT/"gap_probability.csv",summaries(by_seed,["bin"],metrics))
    done("bounds",seed_panel_bucket_rows=len(raw))


KEY_FIELDS={"mechanism","dimension","data_seed","M","R","reference_level","gap","scope","triplets"}


def analysis():
    require("tails")
    var=pd.read_csv(OUT/"variance_decomposition.csv")
    finite=pd.read_csv(OUT/"finite_R_bias.csv")
    margin=pd.read_csv(OUT/"effective_margin.csv")
    tail=pd.read_csv(OUT/"tail_analysis.csv")
    strata=[[],["mechanism"],["dimension"],["mechanism","dimension"]]
    metrics=["distance_bias","distance_variance","distance_mse","history_variance","future_variance",
             "effective_margin","ranking_error","total_variance","U_history_variance","U_future_variance"]
    fit=factorial(var,metrics,strata)
    sub=margin[(margin.scope=="all") & (margin.gap!="all")]
    gap_fit=factorial(sub,["history_variance","future_variance","effective_margin","ranking_error",
                          "history_margin_bias","future_R_margin_bias"],[["gap"],["mechanism","gap"],["dimension","gap"]])
    write_csv(OUT/"mr_interaction.csv",pd.concat([fit,gap_fit],ignore_index=True))
    write_csv(OUT/"mr_axis_comparisons.csv",axes(var,metrics,strata))
    cols=["pair_correction","R_times_pair_correction","heldout_v_bias","heldout_u_bias","heldout_violation_pair",
          "gap_correction_abs","gap_share_after_cancellation","heldout_gap_bias_residual"]
    write_csv(OUT/"finite_R_bias_summary.csv",summaries(finite,["mechanism","R"],cols))
    write_csv(OUT/"finite_R_axis_comparisons.csv",axes(finite,cols,strata))
    stats=[]
    for key,part in finite.groupby(["mechanism","R"]):
        from .statistical_tests import interval
        by_seed=part.groupby("data_seed")[["heldout_violation_pair","heldout_gap_bias_residual","heldout_u_bias"]].mean()
        for metric,series in by_seed.items():
            stats.append(dict(mechanism=key[0],R=key[1],metric=metric,**interval(series,test=True)))
    from .statistical_tests import adjust
    write_csv(OUT/"finite_R_heldout_tests.csv",adjust(pd.DataFrame(stats),["metric"]))
    write_csv(OUT/"tail_analysis_summary.csv",summaries(tail,["mechanism","dimension","M"],
                        ["norm_q99_to_median","norm_q999_to_median","norm_excess_kurtosis","norm_mean_square"]))
    done("analysis",factorial_rows=len(fit)+len(gap_fit))
