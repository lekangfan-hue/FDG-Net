"""Conditional V/U bias checks with a disjoint held-out archived cloud."""
import numpy as np

from experiments.v2_3_finite_sample_geometry.estimation import margins
from .common import PLAN


def bias_rows(v,u,correction,reference,left,right,identity):
    train,heldout=slice(0,PLAN["future_clouds"]-1),PLAN["future_clouds"]-1
    conditional=u[:,train].mean(axis=1)
    expected=correction[:,train].mean(axis=1)
    v_difference=v[:,heldout]-conditional
    u_difference=u[:,heldout]-conditional
    gv,gu,g_expected=(margins(x,left,right) for x in (v_difference,u_difference,expected))
    total_pair=np.abs(expected[...,left])+np.abs(expected[...,right])
    ratio=np.abs(g_expected).sum()/total_pair.sum()
    true=reference**2
    # Pointwise V/U identities use zero diagonals. Cloud 5 comparisons use no fitted
    # statistic from cloud 5 in their plug-in conditional centering.
    finite=dict(**identity,pair_correction=float(correction.mean()),R_times_pair_correction=float(correction.mean()*identity["R"]),
                heldout_v_bias=float(v_difference.mean()),heldout_u_bias=float(u_difference.mean()),
                heldout_violation_pair=float((v_difference-expected).mean()),
                gap_correction_abs=float(np.abs(margins(correction,left,right)).mean()),
                gap_correction_signed=float(margins(correction,left,right).mean()),
                gap_share_after_cancellation=float(ratio),heldout_gap_v_bias=float(gv.mean()),
                heldout_gap_u_bias=float(gu.mean()),heldout_gap_bias_residual=float((gv-g_expected).mean()),
                heldout_gap_bias_residual_rms=float(np.sqrt(np.square((gv-g_expected).mean(axis=0)).mean())))
    comp=dict(**identity,V_squared_bias=float((v-true).mean()),U_squared_bias=float((u-true).mean()),
              V_squared_mse=float(np.square(v-true).mean()),U_squared_mse=float(np.square(u-true).mean()),
              V_squared_variance=float(v.var(axis=(0,1)).mean()),U_squared_variance=float(u.var(axis=(0,1)).mean()),
              U_negative_count=int((u<0).sum()),U_negative_fraction=float((u<0).mean()),
              correction_identity_max_abs=float(np.abs(v-u-correction).max()),
              gap_identity_max_abs=float(np.abs(margins(v,left,right)-margins(u,left,right)-margins(correction,left,right)).max()))
    return finite,comp
