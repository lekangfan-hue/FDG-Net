"""Shared full-mean U label and anchor-preserving component ablations."""
import numpy as np
from fdgnet.mc_pos.mc_sampling import stream_seed
from .nested_variance import nested
from .reliability import shuffle_pairs

PAIRS = (("U-Variance","U-Variance-Shuffled"),
         ("U-History-Variance","U-History-Shuffled"),
         ("U-Future-Variance","U-Future-Shuffled"))
METHODS = ("U-Hard", *(name for pair in PAIRS for name in pair))


def components(gaps):
    moment = nested(gaps)
    h = moment.history / moment.b
    f = moment.future / (moment.b * moment.c)
    mean_var = moment.mean_variance
    np.testing.assert_allclose(h + f, mean_var, rtol=1e-10, atol=1e-15)
    if (f < 0).any() or (mean_var < 0).any():
        raise ArithmeticError("Negative mean or future variance")
    return dict(mean=moment.mean, history=moment.history, future=moment.future,
                h=h, f=f, mean_variance=mean_var)


def statistics(w):
    # Canonical order gives identical floating point reductions after permutation.
    values = np.sort(w,axis=-1)
    total = values.sum(axis=-1)
    square = np.square(values).sum(axis=-1)
    return dict(total=total,square=square,weight_mean=values.mean(-1),
                weight_std=values.std(-1),coverage=(values>0).mean(-1),
                ess=np.divide(total**2,square,out=np.zeros_like(total),where=square>0))


def verify_pair(w, shuffled, anchors):
    for anchor in np.unique(anchors):
        idx = anchors==anchor
        np.testing.assert_array_equal(np.sort(w[idx]),np.sort(shuffled[idx]))
    assert statistics(w)==statistics(shuffled)
    if np.array_equal(w,shuffled):
        raise ValueError("Ineffective panel permutation")


def weights(parts, anchors, cv, seed, key):
    if not np.isfinite(cv) or cv<=0:
        raise ValueError("Expected positive training scale")
    labels = np.sign(parts["mean"])
    valid = labels!=0
    result = {"U-Hard":valid.astype(float)}
    seeds = []
    for (method,control),v in zip(PAIRS,(parts["mean_variance"],np.maximum(parts["h"],0),parts["f"])):
        native = np.where(valid,cv/(cv+v),0.)
        if not np.isfinite(native).all() or (native<0).any() or (native>1).any():
            raise ArithmeticError(method)
        root = stream_seed("rag-v1.1-shuffle",seed,method,*key)
        shuffled = shuffle_pairs(native[None],anchors,np.random.default_rng(root),valid)[0]
        verify_pair(native,shuffled,anchors)
        result[method],result[control] = native,shuffled
        seeds.append(str(root))
    return labels,result,seeds
