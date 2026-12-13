"""Frozen supervision from estimated moments; reference arrays are evaluation-only."""
import numpy as np
from fdgnet.mc_pos.mc_sampling import stream_seed
from .estimators import from_terms, gap_arrays
from .reliability import score_bank


def estimated_gaps(raw, off, diag, n, r):
    pairs = np.triu_indices(n, 1)
    return gap_arrays(*from_terms(raw,off,diag,pairs,r),n)


def build(gaps, triples, scale, key, shuffle_seed, history_ids):
    rng = stream_seed("rag-weight-shuffle",shuffle_seed,*key)
    return score_bank(gaps,triples[0],scale,rng,history_ids)
