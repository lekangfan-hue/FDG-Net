"""Independent, evaluation-only repeat for Gate A on the original V2.3 panels.

Run with CUDA_VISIBLE_DEVICES=1, OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
The archive is used only to validate identities. Independent streams supply
every historical likelihood, fitted mixing weight and future path.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.v2_3_2_theory_validation.common import (
    ALLOC, KEY, NAMES, OLD, PLAN, ROOT, git, old_panel, utc, write_json,
)
from experiments.v2_3_2_theory_validation.energy_estimators import (
    diameter_components, energy_squared_v_pairs,
)
from experiments.v2_3_finite_sample_geometry.estimation import (
    fit_weights, future_clouds, historical_likelihoods, margins, pair_to_triplets,
)
from experiments.v2_3_finite_sample_geometry.oracle import panel, role_seed
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories

OUT = ROOT / "outputs/RAG-Net/V1.0/reliability/repeat"
ROLE = "rag-net-v1-evaluation-repeat-1"
EM = dict(OLD["EM"], max_iterations=300)
B, C, N = OLD["B"], OLD["vote_clouds"] + 1, OLD["contexts"]
SMOKE = tuple(f"{m}_d{d}_s2036" for m in ("gaussian", "gaussian_mixture", "student_t") for d in (4, 8))
SOURCES = [
    Path(__file__), ROOT / "configs/V2.3/factorial.yaml", ROOT / "configs/V2.3.2/theory_validation.yaml",
    ROOT / "experiments/v2_3_finite_sample_geometry/estimation.py",
    ROOT / "experiments/v2_3_finite_sample_geometry/oracle.py",
    ROOT / "experiments/v2_3_2_theory_validation/energy_estimators.py",
    ROOT / "fdgnet/ucogl/distances.py", ROOT / "fdgnet/mc_pos/distances.py",
]
SIGNATURE = hashlib.sha256(b"".join(p.read_bytes() for p in SOURCES)).hexdigest()


def roots(key):
    historical = [str(role_seed(key, "finite_history", i)) for i in range(N)]
    future = [[str(role_seed(key, "finite_future", b, i)) for i in range(N)] for b in range(B)]
    return np.array(historical), np.array(future)


def stream_check():
    """Protect against overlap with original sampling roots within and across panels."""
    used, new = set(), set()
    for ident in NAMES.values():
        key = tuple(ident[k] for k in KEY)
        for target, key_parts in ((used, key), (new, key + (ROLE,))):
            history, future = roots(key_parts)
            target.update(history)
            target.update(future.ravel())
    expected = N * (B + 1) * len(NAMES)
    if len(used) != expected or len(new) != expected or not used.isdisjoint(new):
        raise ValueError("Repeat roots must be unique and disjoint from the archived data")
    return expected


def validate_fixed_panel(name, bank, triples, left, right):
    with np.load(old_panel(name), allow_pickle=False) as archive:
        for field, actual in dict(histories=bank.histories, conditions=bank.conditions, scales=bank.scales,
                                  oracle_weights=bank.true_weights, triplets=triples, triplet_left=left,
                                  triplet_right=right, allocation=ALLOC).items():
            np.testing.assert_array_equal(archive[field], actual)
        history, future = roots(bank.key)
        np.testing.assert_array_equal(archive["history_stream_roots"], history)
        np.testing.assert_array_equal(archive["future_stream_roots"], future)
    h = hashlib.sha256()
    for array in (bank.histories, bank.conditions, bank.scales, bank.true_weights, triples):
        h.update(array.tobytes())
    return h.hexdigest()


def compute(bank, left, right, device):
    """Evaluate signed U gaps using the same anchor cloud for both distances."""
    offsets = N * np.arange(B * C)[:, None]
    pi, pj = [(offsets + col).ravel() for col in bank.pairs]
    likelihood = historical_likelihoods(bank, max(OLD["M"]), B)
    pairs, fits = [], []
    for m in OLD["M"]:
        fit = fit_weights(likelihood[:, :, :m], EM)
        fits.append(fit)
        samples = future_clouds(bank, fit.weights, C, max(OLD["R"]))
        z = transform_trajectories(samples, bank.scales, TRAJECTORY)
        del samples
        for r in OLD["R"]:
            selected = z[..., :r, :].reshape(B * C * N, r, -1)
            raw, offdiag, diagonal = energy_squared_v_pairs(selected, pi, pj, device)
            _, u, _ = diameter_components(raw.reshape(B, C, -1), offdiag.reshape(B, C, N),
                                          diagonal.reshape(B, C, N), *bank.pairs, r)
            pairs.append(u)
        del selected, z
    u = np.stack(pairs)
    means = margins(u, left, right).mean(axis=2)
    if means.shape != (len(ALLOC), B, PLAN["triplets"]) or not np.isfinite(means).all():
        raise ValueError("Invalid signed gaps for independent repeat")
    return dict(u=u, means=means, em_iterations=np.stack([f.iterations for f in fits]),
                em_converged=np.stack([f.converged for f in fits]),
                em_final_change=np.stack([f.final_change for f in fits]))


def capture(name):
    torch.set_num_threads(1)
    path = OUT / f"{name}.npz"
    ident = NAMES[name]
    key = tuple(ident[k] for k in KEY)
    new_key = key + (ROLE,)
    history, future = roots(new_key)
    if not path.exists():
        clock = perf_counter()
        device = torch.device("cuda:0")
        gpu = torch.cuda.get_device_name(device)
        if "4090" not in gpu:
            raise ValueError(f"Expected RTX 4090, got {gpu}")
        torch.cuda.reset_peak_memory_stats(device)
        bank = panel(*key, OLD)
        triples, left, right = pair_to_triplets(bank.pairs, N)
        panel_hash = validate_fixed_panel(name, bank, triples, left, right)
        data = compute(replace(bank, key=new_key), left, right, device)
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **data, allocation=np.array(ALLOC), triplets=triples,
                                history_stream_roots=history, future_stream_roots=future, signature=SIGNATURE,
                                panel_hash=panel_hash, role=ROLE, name=name, device=gpu,
                                physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES", "unspecified"),
                                peak_bytes=torch.cuda.max_memory_allocated(device), seconds=perf_counter()-clock)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as raw:
        if str(raw["signature"]) != SIGNATURE or str(raw["name"]) != name:
            raise ValueError(f"Incompatible stored data {path}")
        np.testing.assert_array_equal(raw["history_stream_roots"], history)
        np.testing.assert_array_equal(raw["future_stream_roots"], future)
        np.testing.assert_array_equal(raw["allocation"], ALLOC)
        u = raw["u"]
        if u.shape != (len(ALLOC), B, C, PLAN["pairs"]) or not np.isfinite(u).all():
            raise ValueError(f"Corrupt U arrays {path}")
        _, left, right = pair_to_triplets(np.triu_indices(N, 1), N)
        np.testing.assert_array_equal(margins(u, left, right).mean(axis=2), raw["means"])
        return dict(**ident, panel=name, panel_hash=str(raw["panel_hash"]),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=float(raw["seconds"]),
                    peak_bytes=int(raw["peak_bytes"]), device=str(raw["device"]), physical_gpu=str(raw["physical_gpu"]),
                    max_iterations=int(raw["em_iterations"].max()), failed=int((~raw["em_converged"]).sum()),
                    max_residual=float(raw["em_final_change"].max()), negative_u=int((u < 0).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    start, clock = utc(), perf_counter()
    if (B, C, N) != (24, 5, 8) or EM["tolerance"] != 1e-4 or len(ALLOC) != 20:
        raise ValueError("Unexpected frozen design")
    OUT.mkdir(exist_ok=True, parents=True)
    commit = git("rev-parse", "HEAD")
    smoke = OUT / "smoke.json"
    if not args.smoke:
        verified = json.loads(smoke.read_text())
        if not verified["complete"] or verified["signature"] != SIGNATURE or verified["failed"]:
            raise RuntimeError("Smoke run required on this code and design")
    count = stream_check()
    names = SMOKE if args.smoke else sorted(NAMES, key=lambda n: (
        NAMES[n]["mechanism"] != "garch", -NAMES[n]["dimension"], NAMES[n]["data_seed"], n))
    workers = min(len(names), args.workers)
    print(f"Starting {len(names)} panels with {workers} workers, {count} distinct new roots", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, row in enumerate(pool.map(capture, names), 1):
            rows.append(row)
            print(f"{i}/{len(names)} {row['panel']} seconds={row['seconds']:.3f} failed={row['failed']}", flush=True)
    failed = sum(row["failed"] for row in rows)
    record = dict(complete=True, start_utc=start, end_utc=utc(), seconds=perf_counter()-clock,
                  git_commit=commit, signature=SIGNATURE, torch=torch.__version__, numpy=np.__version__,
                  seed_role=ROLE, config="configs/V2.3/factorial.yaml", cap_override=EM,
                  split="independent risk evaluation only", training_seeds=[],
                  data_seeds=sorted({row["data_seed"] for row in rows}), workers=workers,
                  total_unique_repeat_roots_checked=count, panel_count=len(rows), cells=len(rows)*len(ALLOC),
                  B=B, C=C, allocation=ALLOC, em_fits=B*len(OLD["M"])*len(rows), failed=failed,
                  max_steps=max(row["max_iterations"] for row in rows),
                  max_residual=max(row["max_residual"] for row in rows), manifests=rows)
    write_json(smoke if args.smoke else OUT / "manifest.json", record)
    print(f"Finished in {record['seconds']:.1f}s with {failed} nonconverged EM fits", flush=True)


if __name__ == "__main__":
    main()
