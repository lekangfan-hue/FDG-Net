"""Study Oracle precision on independent streams of unbiased squared Energy estimates."""

from time import perf_counter

import numpy as np
import torch

from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.mc_pos.evaluation import safe_rho
from fdgnet.ucogl.distances import _self_l2_means, trajectory_energy_distance_pairs, transform_trajectories
from experiments.v2_3_finite_sample_geometry.oracle import _quadrature, panel, role_seed
from .common import KEY, OLD_CONFIG, PLAN, destination, json_write, metadata, run_entry, save_archive


def distances(squared):
    return np.sqrt(np.maximum(squared, 0))


def block_squared(bank, n, stream, block, device):
    samples = np.stack([bank.draw(i, n, "v2.3.1-reference-block", stream, block)
                        for i in range(len(bank.histories))])
    z = transform_trajectories(samples, bank.scales, TRAJECTORY)
    v = trajectory_energy_distance_pairs(z, *bank.pairs, device=device)
    w = _self_l2_means(torch.as_tensor(z, device=device), batch_anchors=2).cpu().numpy()
    i, j = bank.pairs
    return v**2 - (w[i] + w[j]) / (n - 1)


def diagnostics(streams, previous, original, target):
    a, b = distances(streams)
    denom = max(target.mean(), 1e-12)
    relative = np.abs(a-b).mean() / denom
    difference = np.abs(target - previous).mean() / denom
    rho = safe_rho(a, b)
    adjacent_rho = safe_rho(target, previous)
    reference_gate = OLD_CONFIG["reference"]
    new = PLAN["reference"]
    passed = (rho >= reference_gate["min_spearman"] and relative <= reference_gate["max_relative_l1"]
              and difference <= new["max_adjacent_relative_l1"] and adjacent_rho >= new["min_adjacent_spearman"]
              and streams.mean(axis=0).min() >= 0)
    return dict(stream_relative_l1=float(relative), stream_spearman=float(rho),
                adjacent_relative_l1=float(difference), adjacent_spearman=float(adjacent_rho),
                original_relative_l1=float(np.abs(target-original).mean()/denom),
                negative_stream_squares=int((streams < 0).sum()), passed=bool(passed))


def capture(path, device):
    out = destination("oracle", path)
    if out.exists() and out.with_suffix(".json").exists():
        return
    start = perf_counter()
    ident = metadata(path)
    bank = panel(*(ident[k] for k in KEY), OLD_CONFIG)
    with np.load(path) as raw:
        original = raw["reference_distance"]
        if not np.array_equal(raw["histories"], bank.histories) or not np.array_equal(raw["scales"], bank.scales):
            raise RuntimeError(f"Oracle panel mismatch: {path.stem}")
    deterministic = bank.key[0] in ("gaussian", "gaussian_mixture")
    records = []
    if deterministic:
        levels = PLAN["reference"]["quadrature_orders"]
        values = _quadrature(bank, levels)
        previous = original
        for order, squared in zip(levels, values):
            target = distances(squared)
            difference = np.abs(previous - target)
            rel = difference.mean() / max(target.mean(), 1e-12)
            records.append(dict(level=order, adjacent_relative_l1=float(rel), max_absolute_delta=float(difference.max()),
                                passed=bool(rel <= OLD_CONFIG["reference"]["analytic_relative_tolerance"])))
            previous = target
        save_archive(out, levels=np.asarray(levels), reference_squared=values)
    else:
        cfg = PLAN["reference"]
        n = OLD_CONFIG["reference"]["draws_per_stream"][0]
        device = torch.device(device)
        previous = original
        blocks = [[] for _ in range(cfg["independent_streams"])]
        levels = [*cfg["multipliers"], cfg["last_multiplier"]]
        for count in levels:
            for k, stream in enumerate(blocks):
                for idx in range(len(stream), count):
                    stream.append(block_squared(bank, n, k, idx, device))
            two = np.asarray(blocks).mean(axis=1)
            target = distances(two.mean(axis=0))
            result = diagnostics(two, previous, original, target)
            records.append(dict(level=count*n, multiplier=count, **result))
            previous = target
            if count >= max(cfg["multipliers"]) and result["passed"]:
                break
        roots = np.asarray([[str(role_seed(bank.key, "v2.3.1-reference-block", i, j, anchor))
                             for i, stream in enumerate(blocks) for j in range(len(stream))]
                            for anchor in range(len(bank.histories))])
        save_archive(out, levels=np.asarray([x["level"] for x in records]), block_squared=np.asarray(blocks),
                     original_distance=original, block_size=n, random_roots=roots)
    json_write(out.with_suffix(".json"), dict(**ident, deterministic=deterministic, attempts=records,
                                             elapsed_seconds=perf_counter()-start, device=str(device)))


if __name__ == "__main__":
    run_entry("oracle", capture)
