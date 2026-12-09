"""Empirical tails of the fixed fitted trajectory laws and squared-gap error."""
import inspect
import numpy as np
import pandas as pd
from scipy.stats import chi2

from experiments.v2_3_finite_sample_geometry.oracle import build
from .common import NAMES, OLD, OUT, done, replay_file, require, write_csv, write_json


def record_conditions():
    student=build("student_t",4,OLD)
    garch=build("garch",4,OLD)
    dfs=student.spec.student_dfs
    floor=1e-12
    if tuple(dfs)!=(4.5,8.,25.) or "1e-12" not in inspect.getsource(student._sample_student_innovations):
        raise RuntimeError("Student-t Oracle implementation differs from the audited branch")
    garch_source=inspect.getsource(garch.sample_future_conditional)+inspect.getsource(garch.marginal_log_likelihood_stationary)
    if garch_source.count("1e4")<2 or "standard_normal" not in garch_source:
        raise RuntimeError("GARCH covariance cap differs from the audited branch")
    evidence={
        "gaussian":dict(tail="finite state mixture of Gaussian AR trajectories",finite_second_moment=True,
                        projection_subgaussian=True),
        "gaussian_mixture":dict(tail="finite three-mode Gaussian mixture",finite_second_moment=True,
                                projection_subgaussian=True),
        "rs_var":dict(tail="bounded finite horizon with exogenous Markov switching; finite Gaussian mixture",
                      finite_second_moment=True,projection_subgaussian=True),
        "garch":dict(tail="predictable Gaussian innovation scale with variance capped at 1e4",
                     finite_second_moment=True,projection_subgaussian=True,conditional_variance_cap=1e4),
        "student_t":dict(tail="polynomial in the ideal t law; numerical Gaussian scale capped by the denominator floor",
                         finite_second_moment=True,projection_subgaussian="only for literal floored simulator; loose bound",
                         degrees_of_freedom=list(dfs),denominator_square_floor=floor,
                         probability_floor_activation=[float(chi2.cdf(v*floor,v)) for v in dfs])}
    write_json(OUT/"moment_assumptions.json",evidence)


def tails():
    require("bounds")
    rows=[]
    for name,ident in NAMES.items():
        with np.load(replay_file(name)) as f:
            for m,med,q95,q99,q999,maximum,second,kurt in f["tail"]:
                rows.append(dict(**ident,M=int(m),median_norm=med,norm_q95=q95,norm_q99=q99,norm_q999=q999,
                                 max_norm=maximum,norm_mean_square=second,norm_excess_kurtosis=kurt,
                                 norm_q99_to_median=q99/med,norm_q999_to_median=q999/med))
    out=pd.DataFrame(rows)
    write_csv(OUT/"tail_analysis.csv",out)
    done("tails",panel_m_rows=len(out))
