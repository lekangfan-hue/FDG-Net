"""Benchmark observed distance work and scoring latency, then apply the frozen budgets."""

from itertools import product
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from torch.overrides import TorchFunctionMode

from fdgnet.mc_pos.soft_ordinal import half_vote
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories
from experiments.v2_3_finite_sample_geometry.estimation import _many_distances, feature_from_repeat_gaps, margins
from experiments.v2_3_finite_sample_geometry.oracle import panel, role_seed
from .common import BASE_PANELS, KEY, METHODS, OLD_CONFIG, OUT, PLAN, SLOPE, destination, guard, json_write
from .common import metadata, run_entry, save_archive


class DistancesObserved(TorchFunctionMode):
    """Count actual output entries of torch.cdist, including within-cloud diagonals."""

    def __init__(self):
        self.calls = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if func is torch.cdist:
            self.calls.append(list(out.shape))
        return out

    @property
    def count(self):
        return int(sum(np.prod(shape) for shape in self.calls))


def paths_for(bank, weights, cap):
    old_r = max(OLD_CONFIG["R"])
    b_total, votes = OLD_CONFIG["B"], OLD_CONFIG["vote_clouds"]
    n = len(bank.histories)
    original = np.empty((b_total, votes, n, old_r, bank.oracle.T, bank.oracle.D), dtype=np.float32)
    more = np.empty((b_total, n, cap, bank.oracle.T, bank.oracle.D), dtype=np.float32)
    for b, i in product(range(b_total), range(n)):
        weight = weights[i, b]
        original[b, :, i] = bank.draw(i, (votes+1)*old_r, "finite_future", b, weights=weight).reshape(
            votes+1, old_r, bank.oracle.T, bank.oracle.D)[:votes]
        if cap:
            more[b, i] = bank.draw(i, cap, "v2.3.1-budget-extension", b, weights=weight)
    return original, more


def hard_cloud(original, extension, r, k):
    old_pool = original[:, :, :, :r, :].transpose(0, 2, 3, 1, 4, 5)
    n, a, _, _, t, d = old_pool.shape
    pooled = old_pool.reshape(n, a, -1, t, d)
    if pooled.shape[2] >= k:
        return pooled[:, :, :k]
    return np.concatenate((pooled, extension[:, :, :k-pooled.shape[2]]), axis=2)


def score(bank, raw, left, right, method, device):
    z = transform_trajectories(raw, bank.scales, TRAJECTORY)
    delta = margins(_many_distances(z, bank.pairs, device), left, right)
    if method == "Hard Ranking":
        return half_vote(delta)
    if method == "MC-POS + Soft-BCE":
        return expit(SLOPE * feature_from_repeat_gaps(delta, OLD_CONFIG))
    votes = half_vote(delta).mean(axis=-2)
    if method == "MC-POS":
        return votes
    eps = OLD_CONFIG["epsilon"]
    return eps + (1 - 2*eps) * half_vote(votes - .5)


def timing(bank, raw, left, right, method, device, cfg):
    def synchronized():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    synchronized()
    clock = perf_counter()
    with DistancesObserved() as observed:
        score(bank, raw, left, right, method, device)
    synchronized()
    instrumented_duration = perf_counter() - clock
    if observed.count == 0:
        raise RuntimeError("No instrumented torch.cdist calls")
    warmups, seconds, peak = [], [], []
    for idx in range(cfg["warmups"] + cfg["timed_repeats"]):
        synchronized()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        begin = perf_counter()
        score(bank, raw, left, right, method, device)
        synchronized()
        elapsed = perf_counter() - begin
        if idx < cfg["warmups"]:
            warmups.append(elapsed)
        else:
            seconds.append(elapsed)
            peak.append(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    return dict(distance_operations=observed.count, call_shapes=observed.calls,
                instrumented_seconds=instrumented_duration, warmup_seconds=warmups,
                formal_seconds=seconds, gpu_peak_bytes=peak,
                median_seconds=float(np.median(seconds)), min_seconds=min(seconds), max_seconds=max(seconds))


def profile(device_name):
    guard()
    cfg = PLAN["budget"]
    device = torch.device(device_name)
    # A fixed shape benchmark samples all dimensions and M/R levels; inference uses all Oracle laws/seeds.
    seed = OLD_CONFIG["first_seed"] + cfg["profiling_seed_offset"]
    dest = OUT / "budget"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for d, m in product(OLD_CONFIG["dimensions"], cfg["profiling_M"]):
        base = BASE_PANELS / f"gaussian_d{d}_s{seed}.npz"
        bank = panel("gaussian", d, seed, OLD_CONFIG)
        with np.load(base) as raw:
            weights = raw["fitted_weights"][OLD_CONFIG["M"].index(m)]
            left, right = raw["triplet_left"], raw["triplet_right"]
        a, extension = paths_for(bank, weights, 4*max(OLD_CONFIG["R"]))
        for r in OLD_CONFIG["R"]:
            stage = dest / "timings" / f"d{d}_m{m}_r{r}.json"
            if not stage.exists():
                cases = [(method, 4*r) for method in METHODS[1:]]
                cases += [("Hard Ranking", round(factor*r)) for factor in cfg["hard_candidates_in_R"]]
                order = np.random.default_rng(role_seed(bank.key, "budget_timing_order", m, r)).permutation(len(cases))
                record = []
                for k in order:
                    method, count = cases[k]
                    raw = hard_cloud(a, extension, r, count) if method == "Hard Ranking" else a[..., :r, :, :]
                    observed = timing(bank, raw, left, right, method, device, cfg)
                    record.append(dict(dimension=d, M=m, R=r, data_seed=seed, method=method, trajectory_count=count,
                                       batch_trajectory_count=count * len(bank.histories) * OLD_CONFIG["B"],
                                       device=str(device), device_name=torch.cuda.get_device_name(device)
                                       if device.type == "cuda" else "CPU",
                                       torch_version=torch.__version__, **observed))
                json_write(stage, record)
            rows.extend(json.loads(stage.read_text()))
            print(f"profiling D={d} M={m} R={r}", flush=True)
    df = pd.DataFrame(rows)
    matches = []
    for (d, m, r), group in df.groupby(["dimension", "M", "R"]):
        hard = group[group.method == "Hard Ranking"]
        soft = group[group.method != "Hard Ranking"]
        assert group["device"].nunique() == 1 and soft.distance_operations.nunique() == 1
        assert int(hard.loc[hard.trajectory_count == 2*r, "distance_operations"].iloc[0]) == int(soft.distance_operations.iloc[0])
        target = float(soft.median_seconds.median())
        chosen = hard.loc[(hard.median_seconds - target).abs().idxmin()]
        matches.append(dict(dimension=int(d), M=int(m), R=int(r), count_A=4*int(r), count_B=2*int(r),
                            count_C=int(chosen.trajectory_count), target_seconds=target, hard_seconds=chosen.median_seconds,
                            relative_time_difference=(chosen.median_seconds-target)/target,
                            match_C=bool(abs(chosen.median_seconds-target)/target <= cfg["runtime_relative_tolerance"]),
                            match_all_C=bool(((chosen.median_seconds-soft.median_seconds).abs()/soft.median_seconds
                                              <= cfg["runtime_relative_tolerance"]).all())))
    df.drop(columns=["call_shapes", "warmup_seconds", "formal_seconds", "gpu_peak_bytes"]).to_csv(dest/"timing_summary.csv", index=False)
    json_write(dest/"allocation.json", matches)


def capture(path, device):
    out = destination("budget", path)
    if out.exists() and out.with_suffix(".json").exists():
        return
    ident = metadata(path)
    alloc = json.loads((OUT/"budget/allocation.json").read_text())
    plan = {(row["M"], row["R"]): row for row in alloc if row["dimension"] == ident["dimension"]}
    assert len(plan) == len(OLD_CONFIG["M"]) * len(OLD_CONFIG["R"])
    bank = panel(*(ident[k] for k in KEY), OLD_CONFIG)
    with np.load(path) as base:
        weights = base["fitted_weights"]
        old_pooled = base["hard_pooled"]
    results_b, results_c = [], []
    for i, m in enumerate(OLD_CONFIG["M"]):
        extra = max(max(0, plan[m,r]["count_C"]-4*r) for r in OLD_CONFIG["R"])
        a, extension = paths_for(bank, weights[i], extra)
        for j, r in enumerate(OLD_CONFIG["R"]):
            cell = plan[m,r]
            cache = {4*r: old_pooled[i*len(OLD_CONFIG["R"])+j]}
            for count in (cell["count_B"], cell["count_C"]):
                if count not in cache:
                    hard = hard_cloud(a, extension, r, count)
                    stack = transform_trajectories(hard, bank.scales, TRAJECTORY)
                    cache[count] = _many_distances(stack, bank.pairs, torch.device(device))
            results_b.append(cache[cell["count_B"]])
            results_c.append(cache[cell["count_C"]])
    save_archive(out, hard_B=np.stack(results_b), hard_C=np.stack(results_c))
    json_write(out.with_suffix(".json"), dict(**ident, device=device))


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--profile":
        profile(sys.argv[2])
    else:
        run_entry("budget", capture)
