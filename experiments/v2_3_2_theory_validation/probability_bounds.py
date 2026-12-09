"""Population Cantelli formula and sample plug-in diagnostics."""
import numpy as np

from .variance_decomposition import variance_components


def cantelli(mean,var):
    m,v=np.broadcast_arrays(np.asarray(mean,dtype=float),np.asarray(var,dtype=float))
    if np.any(v<0) or not (np.isfinite(m).all() and np.isfinite(v).all()):
        raise ValueError("Cantelli requires finite moments and a nonnegative total variance")
    out=np.ones(m.shape,dtype=float)
    return np.divide(v,v+m*m,out=out,where=m>0)


def bound_values(z):
    mean=z.mean(axis=(0,1))
    hist,future,var,_,_=variance_components(z)
    full=cantelli(mean,var)
    cut=len(z)//2
    app=z[:cut]
    _,_,first_var,_,_=variance_components(app)
    train=cantelli(app.mean(axis=(0,1)),first_var)
    weak=(z<=0).mean(axis=(0,1))
    heldout=(z[cut:]<=0).mean(axis=(0,1))
    return dict(effective_margin=mean,history_variance=hist,future_variance=future,total_variance=var,
                plugin_bound=full,weak_error=weak,plugin_slack=full-weak,noninformative=(mean<=0),
                same_sample_violation=weak>full+1e-12,split_bound=train,split_error=heldout,
                split_slack=train-heldout,split_violation=heldout>train+1e-12)


def group_means(values,use):
    return {key:float(np.asarray(x)[use].mean()) for key,x in values.items()}
