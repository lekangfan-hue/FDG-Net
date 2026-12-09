"""Paired inference with independent data seeds and nested training repetitions."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from fdgnet.ucogl.statistics import holm_adjust


def signed_sums(values):
    sums=np.array([0.])
    for x in values:
        sums=np.concatenate((sums-x,sums+x))
    return sums


def exact_sign_flip(values):
    values=np.asarray(values,dtype=float)
    if not len(values):
        return np.nan
    cut=len(values)//2
    left,right=signed_sums(values[:cut]),np.sort(signed_sums(values[cut:]))
    threshold=abs(values.sum())
    slack=np.finfo(float).eps*max(np.abs(values).sum(),np.finfo(float).tiny)*32
    if threshold<=slack:
        return 1.
    threshold-=slack
    count=np.searchsorted(right,-threshold-left,side="right").sum()
    count+=(len(right)-np.searchsorted(right,threshold-left,side="left")).sum()
    return float(count/(len(left)*len(right)))


def seed_statistics(frame, column):
    seed=frame.groupby(["data_seed","train_seed"])[column].mean().unstack()
    seed=seed.dropna(how="any")
    values=seed.to_numpy(float)
    n,k=values.shape
    if not n or not k:
        return dict(n_seeds=0,n_train_seeds=k,mean=np.nan,low=np.nan,high=np.nan,dz=np.nan,p_exact=np.nan)
    seed_means=values.mean(axis=1)
    rng=np.random.default_rng(3518)
    idx=rng.integers(n,size=(2000,n,1))
    inner=rng.integers(k,size=(2000,n,k))
    bootstrap=values[idx,inner].mean(axis=(1,2))
    low,high=np.quantile(bootstrap,[.025,.975])
    sd=seed_means.std(ddof=1) if n>1 else 0.
    return dict(n_seeds=n,n_train_seeds=k,mean=seed_means.mean(),low=low,high=high,
                dz=seed_means.mean()/sd if sd>1e-14 else np.nan,p_exact=exact_sign_flip(seed_means))


def paired(frame, comparison, metric):
    a,b=comparison
    cells=frame.groupby(["data_seed","train_seed","method"])[metric].mean().unstack("method")
    if a not in cells or b not in cells:
        return seed_statistics(frame.iloc[:0].assign(delta=np.nan),"delta")
    v=(cells[a]-cells[b]).rename("delta").reset_index()
    return seed_statistics(v.dropna(),"delta")


def adjust(table, keys: Sequence[str]):
    table["p_holm"]=np.nan
    good=table.dropna(subset=["p_exact"])
    for _,ind in good.groupby(list(keys)).groups.items():
        table.loc[ind,"p_holm"]=holm_adjust(table.loc[ind,"p_exact"])
    return table
