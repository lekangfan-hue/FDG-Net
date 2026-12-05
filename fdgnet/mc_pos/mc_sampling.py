"""Independent Oracle streams and fixed-budget regrouping."""

from dataclasses import dataclass
import hashlib

import numpy as np

from fdgnet.ucogl.oracle import build_ucogl_oracle, generate_grouped_anchors
from fdgnet.v2_2_1.oracle.posterior_sampling import sample_posterior_mixture_futures
from .distances import energy_values, pair_indices, symmetric_matrix


@dataclass(frozen=True)
class Allocation:
    R: int
    M: int

    def __post_init__(self):
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in (self.R, self.M)):
            raise ValueError("R and M must be positive integers")

    @property
    def B(self):
        return self.R * self.M


def stream_seed(*parts):
    key = "|".join(str(x) for x in ("fdgnet-mc-pos", *parts))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big")


def draw(oracle, anchors, count, *stream):
    return np.stack([
        sample_posterior_mixture_futures(oracle, x, c, count, stream_seed(*stream, i), p)
        for i, (x, c, p) in enumerate(zip(anchors["history_raw"], anchors["condition_raw"], anchors["posterior"]))
    ])


def split_anchors(mechanism, seed, cfg, *, include_test=True):
    mode = cfg["task_mode"]
    ds = cfg["dataset"]
    oracle = build_ucogl_oracle(mechanism, mode, ds["history_length"], ds["prediction_length"])
    roles = ("train", "validation", "test") if include_test else ("train", "validation")
    splits = {
        role: generate_grouped_anchors(oracle, ds[f"{role}_groups"], ds["anchors_per_group"],
                                       stream_seed(mechanism, seed, role, "anchors"), mode)
        for role in roles
    }
    scales = np.maximum(splits["train"]["future_observed_raw"].reshape(-1, oracle.D).std(axis=0), 1e-4)
    return oracle, splits, scales


def repeat_matrices(cloud, groups, scales, allocation, device):
    pairs = pair_indices(groups)
    if cloud.shape[1] < allocation.B:
        raise ValueError("Trajectory pool is smaller than the requested budget")
    values = np.stack([
        energy_values(cloud[:, r * allocation.M:(r + 1) * allocation.M], scales, pairs, device)
        for r in range(allocation.R)
    ])
    return symmetric_matrix(values, pairs, len(groups))


def pooled_matrix(cloud, groups, scales, count, device, *, within=False):
    pairs = pair_indices(groups, within=within)
    return symmetric_matrix(energy_values(cloud[:, :count], scales, pairs, device), pairs, len(groups))
