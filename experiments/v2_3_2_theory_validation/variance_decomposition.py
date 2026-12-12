"""Balanced nested variance estimates with an untruncated history component."""
import numpy as np


def variance_components(g):
    """Use the first two axes for history repeats and within-history clouds."""
    b, c = g.shape[:2]
    if b < 2 or c < 2:
        raise ValueError("Nested variance estimation needs at least two histories and two clouds")
    within=g.var(axis=1,ddof=1).mean(axis=0)
    between=g.mean(axis=1).var(axis=0,ddof=1)
    history=between-within/c
    total=history+within
    pooled=g.var(axis=(0,1),ddof=0)
    # This pooled identity is algebraic, including for dependent histories.
    # Unbiased component estimation has additional sampling assumptions.
    identity=np.abs(pooled-((b-1)/b*between+(c-1)/c*within)).max()
    return history,within,total,pooled,float(identity)


def variance_row(gv,gu,root,reference,ranking,mean,ident):
    hist,future,total,pooled,identity=variance_components(gv)
    uh,uf,ut,up,u_id=variance_components(gu)
    distance_bias=root.mean(axis=(0,1))-reference
    return dict(**ident,history_variance=float(hist.mean()),future_variance=float(future.mean()),
                total_variance=float(total.mean()),empirical_total_variance=float(pooled.mean()),
                U_history_variance=float(uh.mean()),U_future_variance=float(uf.mean()),U_total_variance=float(ut.mean()),
                U_empirical_total_variance=float(up.mean()),negative_history_fraction=float((hist<0).mean()),
                U_negative_history_fraction=float((uh<0).mean()),pooled_identity_max_abs=max(identity,u_id),
                distance_bias=float(distance_bias.mean()),distance_variance=float(root.var(axis=(0,1)).mean()),
                distance_mse=float(np.square(root-reference).mean()),effective_margin=float(mean.mean()),
                ranking_error=float(ranking.mean()))
