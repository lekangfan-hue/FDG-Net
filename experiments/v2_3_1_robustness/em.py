"""Vary only finite-history EM settings on archived V2.3 anchors."""

from time import perf_counter

import numpy as np
import torch

from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories
from experiments.v2_3_finite_sample_geometry.estimation import (
    _many_distances, fit_weights_legacy_global, historical_likelihoods,
)
from experiments.v2_3_finite_sample_geometry.oracle import panel
from .common import ALLOCATIONS, KEY, OLD_CONFIG, PLAN, destination, json_write, metadata, run_entry, save_archive


def alternatives():
    original = OLD_CONFIG["EM"]
    cap = PLAN["em"]["prior_cap"]
    yield from ((f"cap{n}", dict(original, max_iterations=n)) for n in PLAN["em"]["caps"][1:])
    for mult in PLAN["em"]["prior_multipliers"]:
        yield f"prior{mult:g}", dict(original, max_iterations=cap, pseudocount=mult * original["pseudocount"])


def forward(bank, weight, device):
    repeats = OLD_CONFIG["B"]
    max_r = max(OLD_CONFIG["R"])
    cloud_count = OLD_CONFIG["vote_clouds"] + 1
    n = len(bank.histories)
    draws = np.empty((repeats, cloud_count, n, max_r, bank.oracle.T, bank.oracle.D), dtype=np.float32)
    for b in range(repeats):
        for i in range(n):
            paths = bank.draw(i, cloud_count * max_r, "finite_future", b, weights=weight[i, b])
            draws[b, :, i] = paths.reshape(cloud_count, max_r, bank.oracle.T, bank.oracle.D)
    z = transform_trajectories(draws, bank.scales, TRAJECTORY)
    return np.stack([_many_distances(z[..., :r, :], bank.pairs, device) for r in OLD_CONFIG["R"]])


def capture(path, device):
    out = destination("em", path)
    if out.exists() and out.with_suffix(".json").exists():
        return
    start = perf_counter()
    ident = metadata(path)
    bank = panel(*(ident[k] for k in KEY), OLD_CONFIG)
    device = torch.device(device)
    with np.load(path) as archive:
        assert np.array_equal(archive["allocation"], ALLOCATIONS)
        assert np.array_equal(archive["histories"], bank.histories) and np.array_equal(archive["oracle_weights"], bank.true_weights)
        assert np.array_equal(archive["conditions"], bank.conditions) and np.array_equal(archive["scales"], bank.scales)
        baseline_weight, baseline_change = archive["fitted_weights"], archive["em_last_change"]
        n_levels = len(OLD_CONFIG["M"])
        original_steps = archive["em_iterations"]
    likelihood = historical_likelihoods(bank, max(OLD_CONFIG["M"]), OLD_CONFIG["B"])
    record, runs = {}, {}
    cache = {}
    for j, m in enumerate(OLD_CONFIG["M"]):
        weight, change, steps = fit_weights_legacy_global(likelihood[:, :, :m], OLD_CONFIG["EM"])
        if not (np.array_equal(weight, baseline_weight[j]) and np.array_equal(change, baseline_change[j])
                and steps == original_steps[j]):
            raise RuntimeError(f"Baseline EM weights or residual were not regenerated exactly: {path.stem}, M={m}")
    cache_stems = {}
    for label, settings in alternatives():
        run_clock = perf_counter()
        weight, change, steps, refs = [], [], [], []
        for j, m in enumerate(OLD_CONFIG["M"]):
            if (settings["pseudocount"] == OLD_CONFIG["EM"]["pseudocount"]
                    and baseline_change[j].max() <= settings["tolerance"]):
                fit = (baseline_weight[j], baseline_change[j], original_steps[j])
            else:
                fit = fit_weights_legacy_global(likelihood[:, :, :m], settings)
            w, delta, step = fit
            weight.append(w)
            change.append(delta)
            steps.append(step)
            if np.array_equal(w, baseline_weight[j]):
                refs.append("baseline")
                continue
            key = (m, w.tobytes())
            if key not in cache:
                stem = f"m{m}_{label}_distance"
                cache[key] = stem
                cache_stems[stem] = forward(bank, w, device)
            refs.append(cache[key])
        record[f"{label}_weights"] = np.stack(weight)
        record[f"{label}_residual"] = np.stack(change)
        record[f"{label}_iterations"] = np.asarray(steps)
        runs[label] = dict(settings=settings, stored_distances=refs, elapsed_seconds=perf_counter()-run_clock)
    save_archive(out, **record, **cache_stems)
    json_write(out.with_suffix(".json"), dict(**ident, variants=runs, elapsed_seconds=perf_counter()-start))


if __name__ == "__main__":
    run_entry("em", capture)
