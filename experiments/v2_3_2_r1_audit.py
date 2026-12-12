"""Regenerate the Batch 1 audit without running any formal experiment phase."""

import argparse
from itertools import chain
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import scipy
import torch

from experiments.v2_3_2_theory_validation.common import (
    ALLOC, NAMES, OLD, PLAN, ROOT, old_panel, replay_file, write_csv, write_json,
)
from experiments.v2_3_2_theory_validation.energy_estimators import (
    diameter_components, energy_squared_v_pairs,
)
from experiments.v2_3_2_theory_validation.variance_decomposition import variance_components
from experiments.v2_3_finite_sample_geometry.estimation import (
    fit_weights, fit_weights_legacy_global, future_clouds, historical_likelihoods, margins,
)
from experiments.v2_3_finite_sample_geometry.oracle import panel, role_seed
from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.ucogl.distances import transform_trajectories


BASELINE = "4dfa3b3d781ce34ba93564cb93dfdbcb3ebf87c2"
AUDIT = ROOT / "outputs/V2.3.2_R1/audit"
SIMULATIONS = 30_000
SIMULATION_SEED = 23201
COVARIANCE_CASES = {"independent": 0.0, "positive": 0.45, "negative": -0.045}
NEW_TESTS = ("test_em_replicate_independence", "test_nested_variance_unbiasedness")


def simulate_variance(covariance, seed):
    b, c = PLAN["history_repeats"], PLAN["future_clouds"]
    tau_sq, future = 1.5, 0.8
    # Compound symmetry is positive definite for all three chosen covariances.
    matrix = (tau_sq - covariance) * np.eye(b) + covariance
    rng = np.random.default_rng(seed)
    means = np.linalg.cholesky(matrix) @ rng.standard_normal((b, SIMULATIONS))
    g = means[:, None, :] + rng.normal(0, np.sqrt(future), (b, c, SIMULATIONS))
    h, f, total, _, identity = variance_components(g)
    centered = means - means.mean(axis=1, keepdims=True)
    mean_diagonal = np.square(centered).sum() / (b * (SIMULATIONS - 1))
    mean_off_diagonal = (np.square(centered.sum(axis=0)).sum()
                         - np.square(centered).sum()) / (b * (b - 1) * (SIMULATIONS - 1))
    row = dict(seed=seed, simulations=SIMULATIONS, B=b, C=c, tau_sq=tau_sq, kappa=covariance,
               empirical_tau_sq=mean_diagonal, empirical_kappa=mean_off_diagonal,
               negative_history_fraction=float((h < 0).mean()), pooled_identity_max_abs=identity)
    for name, estimates, expected in (
        ("history", h, tau_sq - covariance),
        ("future", f, future),
        ("total", total, tau_sq - covariance + future),
    ):
        mean = estimates.mean()
        mcse = estimates.std(ddof=1) / np.sqrt(SIMULATIONS)
        row.update({f"{name}_expected": expected, f"{name}_mean": mean,
                    f"{name}_mcse": mcse, f"{name}_z": (mean - expected) / mcse})
    return row


def count_stream_roots():
    n, b = PLAN["contexts"], PLAN["history_repeats"]
    keys = []
    for ident in NAMES.values():
        key = tuple(ident[k] for k in ("mechanism", "dimension", "data_seed"))
        keys.append(role_seed(key, "context"))
        keys.extend(role_seed(key, role, i) for role in ("normalization", "finite_history") for i in range(n))
        keys.extend(role_seed(key, "finite_future", j, i) for j in range(b) for i in range(n))
    if len(set(keys)) != len(keys):
        raise RuntimeError("An audited sampling seed root was reused")
    return len(keys)


def energy_views(samples, bank, r_levels, device):
    z = transform_trajectories(samples, bank.scales, TRAJECTORY)
    b, c, n = z.shape[:3]
    offsets = n * np.arange(b * c)[:, None]
    pair_i, pair_j = ((offsets + x).ravel() for x in bank.pairs)
    for r in r_levels:
        psi = z[..., :r, :].reshape(b * c * n, r, z.shape[-1])
        raw, within, diagonal = energy_squared_v_pairs(psi, pair_i, pair_j, device)
        raw = raw.reshape(b, c, -1)
        v, u, _ = diameter_components(raw, within.reshape(b, c, n), diagonal.reshape(b, c, n),
                                       *bank.pairs, r)
        root = np.sqrt(np.maximum(raw, 0)).astype(np.float32)
        yield raw, root, v, u


def compare_panel(ident, device):
    key = tuple(ident[k] for k in ("mechanism", "dimension", "data_seed"))
    name = f"{key[0]}_d{key[1]}_s{key[2]}"
    bank = panel(*key, OLD)
    n, b, c = (PLAN[k] for k in ("contexts", "history_repeats", "future_clouds"))
    likelihoods = historical_likelihoods(bank, max(PLAN["M"]), b)
    with np.load(old_panel(name)) as archive, np.load(replay_file(name)) as reconstruction:
        checks = dict(
            histories=bank.histories, conditions=bank.conditions, scales=bank.scales,
            oracle_weights=bank.true_weights, allocation=np.asarray(ALLOC),
            history_stream_roots=[str(role_seed(bank.key, "finite_history", i)) for i in range(n)],
            future_stream_roots=[[str(role_seed(bank.key, "finite_future", j, i)) for i in range(n)]
                                 for j in range(b)],
        )
        for field, value in checks.items():
            np.testing.assert_array_equal(archive[field], value, err_msg=f"{name}: {field}")

        tol = OLD["EM"]["tolerance"]
        max_r = max(PLAN["R"])
        left, right = archive["triplet_left"], archive["triplet_right"]
        step_rows, convergence_rows, weight_rows, gap_rows = [], [], [], []
        for idx, m in enumerate(PLAN["M"]):
            local = likelihoods[:, :, :m]
            old, old_change, old_steps = fit_weights_legacy_global(local, OLD["EM"])
            np.testing.assert_array_equal(old, archive["fitted_weights"][idx])
            np.testing.assert_array_equal(old_change, archive["em_last_change"][idx])
            assert old_steps == archive["em_iterations"][idx]
            new = fit_weights(local, OLD["EM"])
            delta_w = np.abs(new.weights - old)
            for j in range(b):
                row = dict(**ident, M=m, replicate=j)
                for context in range(n):
                    for state in range(bank.oracle.K):
                        index = (context, j, state)
                        weight_rows.append(dict(**row, context=context, state=state,
                            old_weight=old[index], new_weight=new.weights[index],
                            weight_change=new.weights[index] - old[index]))
                step_rows.append(dict(**row, old_global_iterations=old_steps,
                                      new_iterations=int(new.iterations[j])))
                convergence_rows.append(dict(**row,
                    old_global_converged=bool(old_change.max() <= tol),
                    old_replicate_final_at_tolerance=bool(old_change[:, j].max() <= tol),
                    new_converged=bool(new.converged[j]), old_final_change=old_change[:, j].max(),
                    new_final_change=new.final_change[j], max_abs_weight_change=delta_w[:, j].max(),
                    mean_abs_weight_change=delta_w[:, j].mean(),
                    changed_weight_entries=int(np.count_nonzero(delta_w[:, j])),
                ))

            old_samples = future_clouds(bank, old, c, max_r)
            new_samples = future_clouds(bank, new.weights, c, max_r)
            unchanged = ~(delta_w != 0).any(axis=(0, 2))
            np.testing.assert_array_equal(old_samples[unchanged], new_samples[unchanged])
            old_views = energy_views(old_samples, bank, PLAN["R"], device)
            new_views = energy_views(new_samples, bank, PLAN["R"], device)
            for r, old_view, new_view in zip(PLAN["R"], old_views, new_views):
                allocation = ALLOC.index((m, r))
                np.testing.assert_allclose(old_view[0], reconstruction["V_raw"][allocation],
                                           atol=2e-5, rtol=1e-4)
                np.testing.assert_allclose(old_view[1], archive["distance"][allocation],
                                           atol=2e-5, rtol=1e-4)
                for kind, a, z in zip(("root", "squared_V", "squared_U"), old_view[1:], new_view[1:]):
                    old_gap, new_gap = margins(a, left, right), margins(z, left, right)
                    np.testing.assert_array_equal(old_gap[unchanged], new_gap[unchanged])
                    absolute = np.abs(new_gap - old_gap)
                    for j in range(b):
                        before, after = np.sign(old_gap[j]), np.sign(new_gap[j])
                        gap_rows.append(dict(**ident, M=m, R=r, replicate=j, gap=kind,
                            comparisons=before.size, max_abs_gap_change=absolute[j].max(),
                            mean_abs_gap_change=absolute[j].mean(),
                            strict_reversals=int((before * after < 0).sum()),
                            tie_changes=int(((before == 0) != (after == 0)).sum()),
                        ))
    return step_rows, convergence_rows, weight_rows, gap_rows


def run_tests():
    with TemporaryDirectory() as tmp:
        result_path = Path(tmp) / "pytest.xml"
        subprocess.run(
            [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "tests",
             "experiments/v2_3_2_theory_validation/tests.py", f"--junitxml={result_path}"],
            cwd=ROOT, check=True,
        )
        cases = ET.parse(result_path).findall(".//testcase")
    results = [dict(suite=case.get("classname"), test=case.get("name"),
                    status=next((flag for flag in ("failure", "error", "skipped")
                                 if case.find(flag) is not None), "passed")) for case in cases]
    new_tests = [row for row in results if row["suite"].split(".")[-1] in NEW_TESTS]
    if not all(any(row["suite"].endswith(suite) for row in new_tests) for suite in NEW_TESTS):
        raise RuntimeError("Missing audit test cases")
    write_csv(AUDIT / "replicate_isolation_tests.csv", pd.DataFrame(
        row for row in new_tests if row["suite"].endswith(NEW_TESTS[0])
    ))
    return dict(tests=len(results), passed=sum(row["status"] == "passed" for row in results),
                skipped=sum(row["status"] == "skipped" for row in results),
                new_tests=len(new_tests), cases=results,
                frozen_theory_tests=sum("TheoryChecks" in row["suite"] for row in results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Torch device for Energy replay")
    args = parser.parse_args()
    device = torch.device(args.device)
    tests = run_tests()
    roots = count_stream_roots()
    simulations = [dict(case=case, **simulate_variance(kappa, SIMULATION_SEED + i))
                   for i, (case, kappa) in enumerate(COVARIANCE_CASES.items())]
    comparisons = []
    panels = []
    for mechanism in PLAN["mechanisms"]:
        # One d=4, first-seed panel per mechanism, including the frozen smoke panel.
        ident = dict(mechanism=mechanism, dimension=4, data_seed=PLAN["first_seed"])
        print(f"Comparing {mechanism} d=4 seed={ident['data_seed']}", flush=True)
        comparisons.append(compare_panel(ident, device))
        panels.append(ident)
    steps, convergence, weights, gaps = [
        list(chain.from_iterable(rows)) for rows in zip(*comparisons)
    ]
    for filename, rows in (("em_iterations", steps), ("em_convergence", convergence),
                           ("em_weights", weights), ("ranking_gap_comparison", gaps),
                           ("nested_variance_simulation", simulations)):
        write_csv(AUDIT / f"{filename}.csv", pd.DataFrame(rows))
    write_json(AUDIT / "test_summary.json", dict(
        baseline=BASELINE, **tests, checked_unique_stream_roots=roots,
        compared_panels=panels, compared_panel_budgets=len(panels) * len(ALLOC),
        exact_archived_em_replay=True, archived_energy_replay_passed=True,
        compared_replicate_fits=len(convergence),
        revised_unconverged=sum(not row["new_converged"] for row in convergence),
        device=str(device), python=platform.python_version(),
        numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
    ))


if __name__ == "__main__":
    main()
