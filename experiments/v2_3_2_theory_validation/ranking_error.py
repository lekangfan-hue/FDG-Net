"""Separate archived half-ties from weak events on pre-square-root gaps."""
import numpy as np

from experiments.v2_3_finite_sample_geometry.estimation import margins
from experiments.v2_3_finite_sample_geometry.metrics import BUCKETS
from .reference_loader import half_error


def triplet_inputs(raw_v, root, true_reference, left, right):
    true=margins(np.square(true_reference),left,right)
    gv=margins(raw_v,left,right)
    archived=margins(root,left,right)
    orient=np.sign(true)
    return true,orient,gv,archived,half_error(archived,true)


def subsets(stable,bins):
    yield "all","all",np.ones_like(stable)
    for i,label in enumerate(BUCKETS):
        keep=bins==i
        yield label,"all",keep
        yield label,"stable",keep&stable


def rounding_counts(raw_v, canonical, root, left,right):
    both_negative=(raw_v[...,left]<0)&(raw_v[...,right]<0)
    g_original=margins(raw_v,left,right)
    g_canonical=margins(canonical,left,right)
    g_archive=margins(root,left,right)
    return dict(raw_negative_pairs=int((raw_v<0).sum()),raw_nonpositive_pairs=int((raw_v<=0).sum()),
                both_negative_triplets=int(both_negative.sum()),
                both_negative_and_root_tie=int((both_negative & (g_archive==0)).sum()),
                raw_gap_tie_count=int((g_original==0).sum()),archived_gap_tie_count=int((g_archive==0).sum()),
                raw_to_archived_direction_changes=int((np.sign(g_original)!=np.sign(g_archive)).sum()),
                raw_to_canonical_direction_changes=int((np.sign(g_original)!=np.sign(g_canonical)).sum()))
