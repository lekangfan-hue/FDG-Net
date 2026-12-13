"""Re-estimate all 400 V2.3 panels with independent EM stops on an RTX 4090.

Use one writer per shard. Reuse the high-precision references and calibration
from the protected archive. No finite history or future distance is reused.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from experiments.v2_3_1_robustness.budget import hard_cloud
from experiments.v2_3_2_theory_validation.common import (
    ALLOC, NAMES, OLD, KEY, ROOT, ROBUSTNESS, old_panel, utc, write_json,
)
from experiments.v2_3_2_theory_validation.energy_estimators import energy_squared_v_pairs
from experiments.v2_3_2_theory_validation.reference_loader import refined
from experiments.v2_3_finite_sample_geometry.estimation import (
    _many_distances, fit_weights, fit_weights_legacy_global, future_clouds, historical_likelihoods,
)
from experiments.v2_3_finite_sample_geometry.oracle import panel, role_seed
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories
from .pilot import OUT, PLAN, SPEC, digest


def capture(name, freeze, alloc, device, signature):
    dest = OUT / "panels" / (name + ".npz")
    meta = dest.with_suffix(".json")
    if dest.exists() and meta.exists():
        receipt = json.loads(meta.read_text())
        if receipt["signature"] != signature or receipt["sha256"] != digest(dest):
            raise ValueError(f"Cannot reuse mismatched result {name}")
        return receipt
    clock = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    ident = NAMES[name]
    bank = panel(*(ident[k] for k in KEY), OLD)
    n, b, c, rmax = OLD["contexts"], OLD["B"], OLD["vote_clouds"] + 1, max(OLD["R"])
    history_roots = np.array([str(role_seed(bank.key, "finite_history", i)) for i in range(n)])
    future_roots = np.array([[str(role_seed(bank.key, "finite_future", h, i)) for i in range(n)]
                            for h in range(b)])
    with np.load(old_panel(name)) as raw:
        for field, value in dict(histories=bank.histories, conditions=bank.conditions, scales=bank.scales,
                                 oracle_weights=bank.true_weights, allocation=ALLOC, history_stream_roots=history_roots,
                                 future_stream_roots=future_roots).items():
            np.testing.assert_array_equal(raw[field], value)
        old_weights = raw["fitted_weights"]
        level, ref, gap, stable, bins = refined(name, raw)
    settings = dict(OLD["EM"], max_iterations=freeze["selected_cap"])
    likelihood = historical_likelihoods(bank, max(OLD["M"]), b)
    plan = {(p["M"], p["R"]): p for p in alloc if p["dimension"] == ident["dimension"]}
    offsets = n * np.arange(b * c)[:, None]
    ii, jj = ((offsets + x).ravel() for x in bank.pairs)
    fit_log, legacy_cap_log = [], []
    results = {k: [] for k in ("V_raw", "diagonal", "within_offdiag", "distance", "distance_cap100",
                               "hard_pooled", "hard_B", "hard_C")}
    for pos, m in enumerate(OLD["M"]):
        window = likelihood[:, :, :m]
        old, _, _ = fit_weights_legacy_global(window, OLD["EM"])
        np.testing.assert_array_equal(old, old_weights[pos])
        fit = fit_weights(window, settings)
        capped = fit_weights(window, OLD["EM"]) if fit.iterations.max() > 100 else fit
        fit_log.append(fit)
        legacy_cap_log.append(capped)
        samples = future_clouds(bank, fit.weights, c, rmax)
        z = transform_trajectories(samples, bank.scales, TRAJECTORY)
        cap = max([0] + [plan[m, r]["count_C"] - 4 * r for r in OLD["R"]])
        extra = np.empty((b, n, cap, bank.oracle.T, bank.oracle.D), dtype=np.float32)
        if cap:
            for h, i in np.ndindex(b, n):
                extra[h, i] = bank.draw(i, cap, "v2.3.1-budget-extension", h, weights=fit.weights[i, h])
        if capped is not fit:
            z100 = transform_trajectories(future_clouds(bank, capped.weights, c, rmax), bank.scales, TRAJECTORY)
        for r in OLD["R"]:
            sub = z[..., :r, :]
            raw_v, offdiag, diag = energy_squared_v_pairs(sub.reshape(b*c*n, r, -1), ii, jj, device)
            if raw_v.min() < -1e-4 or not np.isfinite(raw_v).all():
                raise FloatingPointError(f"Invalid V squared on {name} at M={m}, R={r}")
            raw_v = raw_v.reshape(b, c, -1)
            distance = np.sqrt(np.maximum(raw_v, 0)).astype(np.float32)
            results["V_raw"].append(raw_v)
            results["within_offdiag"].append(offdiag.reshape(b,c,n))
            results["diagonal"].append(diag.reshape(b,c,n))
            results["distance"].append(distance)
            results["distance_cap100"].append(distance if capped is fit else
                                               _many_distances(z100[..., :r, :], bank.pairs, device))
            # A reproduces the original pooling order, B and C use the original round-robin prefixes.
            pool = sub[:, :4].transpose(0, 2, 1, 3, 4).reshape(b, n, 4*r, -1)
            cache = {4*r: _many_distances(pool, bank.pairs, device)}
            results["hard_pooled"].append(cache[4*r])
            for tag in ("B", "C"):
                k = plan[m,r]["count_" + tag]
                if k not in cache:
                    cloud = hard_cloud(samples[:, :4], extra, r, k)
                    mapped = transform_trajectories(cloud, bank.scales, TRAJECTORY)
                    cache[k] = _many_distances(mapped, bank.pairs, device)
                results["hard_" + tag].append(cache[k])

    fields = {key: np.stack(values) for key, values in results.items()}
    for label, attr in (("fitted_weights","weights"), ("em_iterations","iterations"),
                        ("em_converged","converged"), ("em_last_change","context_change"),
                        ("em_final_change","final_change")):
        fields[label] = np.stack([getattr(emp, attr) for emp in fit_log])
    fields.update(allocation=np.asarray(ALLOC), history_stream_roots=history_roots, future_stream_roots=future_roots,
                  converged_cap100=np.stack([f.converged for f in legacy_cap_log]),
                  reference_distance=ref, reference_gap=gap, stable=stable, bins=bins, signature=signature)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_suffix(".partial")
    with pending.open("wb") as f:
        np.savez_compressed(f, **fields)
    pending.replace(dest)
    receipt = dict(**ident, signature=signature, sha256=digest(dest), end_utc=utc(), reference=level,
                   base_sha256=digest(old_panel(name)), refined_sha256=digest(ROBUSTNESS/"oracle/panels"/dest.name),
                   failed=int((~fields["em_converged"]).sum()), failed100=int((~fields["converged_cap100"]).sum()),
                   max_change=float(fields["em_final_change"].max()), max_steps=int(fields["em_iterations"].max()),
                   peak_bytes=torch.cuda.max_memory_allocated(device), device=torch.cuda.get_device_name(device),
                   physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), elapsed=time.perf_counter()-clock)
    write_json(meta, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards
    freeze = json.loads((OUT / "frozen.json").read_text())
    assert freeze["plan_sha256"] == digest(SPEC)
    assert freeze["original_design_sha256"] == digest(ROOT / PLAN["design"])
    assert freeze["pilot_sha256"] == digest(OUT / "pilot.csv")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if "4090" not in gpu:
        raise RuntimeError(f"Expected 4090, received {gpu}")
    torch.set_num_threads(1)
    budget = ROBUSTNESS / "budget/allocation.json"
    alloc = json.loads(budget.read_text())
    assert sum(row["match_all_C"] for row in alloc) == 51
    signature = digest(SPEC) + digest(__file__) + digest(budget) + str(freeze["selected_cap"])
    started = utc()
    names = sorted(NAMES, key=lambda key: (NAMES[key]["data_seed"], -NAMES[key]["dimension"], key))
    if args.smoke:
        names = ["gaussian_d4_s2036", "student_t_d4_s2036", "garch_d16_s2036"]
    jobs = names[args.shard::args.shards]
    print(f"start {started}, {gpu}, {len(jobs)} panels, cap={freeze['selected_cap']}", flush=True)
    for index, name in enumerate(jobs, 1):
        row = capture(name, freeze, alloc, device, signature)
        print(f"{index}/{len(jobs)} {name} {row['elapsed']:.2f}s {row['peak_bytes']/2**20:.0f} MiB "
              f"failed={row['failed']}, failed100={row['failed100']}", flush=True)
    tag = "smoke" if args.smoke else f"worker_{args.shard}"
    write_json(OUT / (tag + ".json"), dict(started=started, ended=utc(), count=len(jobs), gpu=gpu,
               signature=signature, panels=jobs, torch=torch.__version__, numpy=np.__version__))


if __name__ == "__main__":
    main()
