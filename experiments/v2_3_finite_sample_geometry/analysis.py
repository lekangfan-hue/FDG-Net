"""Validate the completed panel grid and estimate paired seed-level effects."""

from itertools import combinations, product
import json

import numpy as np
import pandas as pd
from scipy.stats import t

from fdgnet.ucogl.statistics import holm_adjust
from .design import OUT, config, data_fingerprint, grid, json_write, protect_history
from .metrics import BUCKETS, classify_reference
from .run import process


KEY = ["mechanism", "dimension", "data_seed"]
CELL = ["M", "R"]
METHODS = ["Hard Ranking", "Fixed Smoothing", "MC-POS", "MC-POS + Soft-BCE"]
ENDPOINTS = ["distance_bias", "distance_abs_bias", "distance_rel_bias", "distance_variance",
             "within_history_future_variance", "between_history_mean_variance", "adjusted_within_history_variance",
             "adjusted_between_history_variance", "distance_bias_squared",
             "distance_mse", "distance_rmse", "spearman", "kendall", "pairwise_accuracy",
             "top_k_precision", "mc_pos_probability_variance", "brier_score", "ece"]
PRIMARY = ["distance_bias", "distance_variance", "distance_mse", "pairwise_accuracy",
           "mc_pos_probability_variance", "brier_score"]
GAP_ENDPOINTS = ["distance_bias", "distance_variance", "distance_mse", "pairwise_accuracy",
                 "stable_pairwise_accuracy", "spearman", "kendall", "brier_score",
                 "ece", "probability_variance", "single_distance_gap_variance"]


class SeedIntervals:
    """Use the data seed as the resampling unit, including paired contrasts."""

    def __init__(self, cfg):
        self.B = cfg["analysis"]["bootstrap_replicates"]
        self.seed = cfg["analysis"]["bootstrap_seed"]
        self.draws = {}

    def summary(self, values, *, test=False):
        x = np.asarray(values, dtype=float)
        x = x[np.isfinite(x)]
        n = len(x)
        result = dict(mean=np.nan, ci_low=np.nan, ci_high=np.nan, n_seeds=n)
        if test:
            result.update(dz=np.nan, p=np.nan)
        if n < 1:
            return result
        if n not in self.draws:
            self.draws[n] = np.random.default_rng(self.seed).integers(n, size=(self.B, n))
        lo, hi = np.quantile(x[self.draws[n]].mean(axis=1), [.025, .975])
        mean = float(x.mean())
        result.update(mean=mean, ci_low=float(lo), ci_high=float(hi))
        if test and n > 1:
            sd = x.std(ddof=1)
            if sd > 1e-14:
                dz = mean / sd
                result.update(dz=dz, p=2 * t.sf(abs(dz) * np.sqrt(n), n - 1))
            elif abs(mean) < 1e-14:
                result.update(dz=0., p=1.)
        return result


def adjusted(rows, strata):
    result = pd.DataFrame(rows)
    result["p_holm"] = np.nan
    present = result.dropna(subset=["p"])
    for _, indices in present.groupby(strata, sort=False, dropna=False).groups.items():
        result.loc[indices, "p_holm"] = holm_adjust(result.loc[indices, "p"])
    return result


def verify_and_index(paths, cfg, destination):
    wanted = set(product(cfg["mechanisms"], cfg["dimensions"], range(cfg["first_seed"], cfg["last_seed"] + 1)))
    observed, attempts, panels, gaps = set(), [], [], []
    fingerprint = data_fingerprint()
    for path in sorted(paths):
        metadata = json.loads(path.with_suffix(".json").read_text())
        identity = tuple(metadata[k] for k in KEY)
        if identity not in wanted or identity in observed or metadata["design_sha256"] != fingerprint:
            raise RuntimeError(f"Unexpected panel identity or baseline: {path}")
        observed.add(identity)
        common = dict(zip(KEY, identity))
        trials = metadata["reference_attempts"]
        with np.load(path) as raw:
            expected = (len(grid(cfg)), cfg["B"], cfg["vote_clouds"] + 1, len(raw["pair_i"]))
            if not np.array_equal(raw["allocation"], grid(cfg)) or raw["distance"].shape != expected:
                raise RuntimeError(f"Invalid M/R/B dimensions: {path}")
            for field in ("distance", "hard_pooled", "reference_distance", "fitted_weights"):
                if not np.isfinite(raw[field]).all():
                    raise RuntimeError(f"Non-finite {field}: {path}")
            true_gap, stable, buckets = classify_reference(
                raw["reference_distance"], raw["reference_streams"], raw["triplet_left"], raw["triplet_right"],
                cfg["reference"]["stable_gap_multiple"])
            if not np.allclose(true_gap, raw["oracle_gap"]):
                raise RuntimeError(f"Oracle ground-truth gap mismatch: {path}")
            for idx, gap in enumerate(BUCKETS):
                mask = buckets == idx
                gaps.append(dict(**common, gap=gap, total=int(mask.sum()), stable=int(stable[mask].sum()),
                                 min_gap=np.abs(true_gap[mask]).min(), max_gap=np.abs(true_gap[mask]).max()))
        for name in ("elapsed_seconds", "EM_above_tolerance", "cuda_peak_allocated_bytes", "gpu", "device"):
            common[name] = metadata[name]
        panels.append(dict(**common, reference_passed=trials[-1]["passed"], attempts=len(trials),
                           robust_share=float(stable.mean()), archive=str(path.relative_to(destination))))
        for i, trial in enumerate(trials, start=1):
            attempts.append(dict(**dict(zip(KEY, identity)), attempt=i, retained=i == len(trials), **trial))
    if wanted != observed:
        raise RuntimeError(f"Missing {len(wanted - observed)} factorial panels: {sorted(wanted - observed)[:12]}")
    for name, items in (("panel_index", panels), ("reference_attempts", attempts), ("reference_gaps", gaps)):
        pd.DataFrame(items).to_csv(destination / f"{name}.csv", index=False)
    return pd.DataFrame(panels)


def effects(frame, strata, metrics, scope, ci, cfg, *, ranking_method="", subset="all"):
    design_levels = pd.MultiIndex.from_tuples(grid(cfg), names=CELL)
    log_m, log_r = np.log2(np.asarray(grid(cfg)).T)
    x, y = log_m - log_m.mean(), log_r - log_r.mean()
    inverse = np.linalg.pinv(np.column_stack((np.ones(len(x)), x, y, x * y)))
    rows = []
    groups = frame.groupby(strata[0] if len(strata) == 1 else strata, sort=True) if strata else [((), frame)]
    for names, group in groups:
        if strata and len(strata) == 1:
            names = (names,)
        for metric in metrics:
            seeds = group.groupby(["data_seed", *CELL])[metric].mean().unstack(CELL)
            values = seeds.reindex(columns=design_levels).dropna().to_numpy()
            coefficients = values @ inverse.T
            for col, term in enumerate(["M", "R", "M×R"], start=1):
                rows.append(dict(scope=scope, subset=subset, method=ranking_method, metric=metric,
                                 term=term, **dict(zip(strata, names)), **ci.summary(coefficients[:, col], test=True)))
    return rows


def axial(frame, cfg, ci):
    rows = []
    for factor, fixed, levels in (("M", "R", cfg["M"]), ("R", "M", cfg["R"])):
        axis = frame.loc[frame[fixed] == max(cfg[fixed])]
        for scope, strata in (("macro", []), ("family", ["mechanism"]), ("dimension", ["dimension"])):
            groups = axis.groupby(strata[0], sort=True) if strata else [(None, axis)]
            for level, group in groups:
                for metric in ENDPOINTS:
                    seed = group.groupby(["data_seed", factor])[metric].mean().unstack(factor)
                    left, right = levels[0], levels[-1]
                    rows.append(dict(axis=factor, fixed_factor=fixed, fixed_value=max(cfg[fixed]), scope=scope,
                                     **({strata[0]: level} if strata else {}), metric=metric,
                                     low=left, high=right, low_mean=seed[left].mean(), high_mean=seed[right].mean(),
                                     **ci.summary(seed[right] - seed[left], test=True)))
    return adjusted(rows, ["axis", "scope"])


def ranking_contrasts(gap, ci):
    rows = []
    for scope, categories in (("macro", []), ("gap", ["gap"])):
        groups = gap.groupby("gap") if categories else [(None, gap)]
        for name, group in groups:
            for metric in ("pairwise_error", "brier_score", "ece", "probability_variance"):
                seed = group.groupby([*CELL, "data_seed", "method"])[metric].mean().unstack("method")
                for (m, r), cell in seed.groupby(level=CELL):
                    for a, b in combinations(METHODS, 2):
                        rows.append(dict(scope=scope, gap=name, M=m, R=r, metric=metric, comparator_a=a, comparator_b=b,
                                         **ci.summary(cell[a] - cell[b], test=True)))
    return adjusted(rows, ["scope", "metric"])


def main():
    protect_history()
    cfg, destination = config("factorial"), OUT / "factorial"
    archives = list((destination / "panels").glob("*.npz"))
    panel_index = verify_and_index(archives, cfg, destination)
    print(f"Validated {len(panel_index)} archives. Computing the per-seed tables.", flush=True)
    slope = json.loads((OUT / "p0/soft_bce_calibration.json").read_text())["slope"]
    dist, gap, _ = process(archives, cfg, slope, destination)
    if not np.allclose(dist.distance_mse, dist.distance_bias_squared + dist.distance_variance, atol=1e-10):
        raise RuntimeError("Finite-panel MSE identity failed")
    if not np.allclose(dist.distance_variance, dist.within_history_future_variance + dist.between_history_mean_variance,
                       atol=1e-10):
        raise RuntimeError("Finite-panel variance identity failed")
    sizes = dist.groupby(["mechanism", "dimension", *CELL]).data_seed.nunique()
    if not (sizes == cfg["last_seed"] - cfg["first_seed"] + 1).all():
        raise RuntimeError("Some cells lost their paired seed replicates")
    dist.loc[dist["R"] == max(cfg["R"])].to_csv(destination / "A_M_axis_by_seed.csv", index=False)
    dist.loc[dist["M"] == max(cfg["M"])].to_csv(destination / "B_R_axis_by_seed.csv", index=False)
    print("Estimating paired factorial effects, simple contrasts and method comparisons.", flush=True)
    ci = SeedIntervals(cfg)
    rows = effects(dist, [], PRIMARY, "macro_primary", ci, cfg)
    rows.extend(effects(dist, [], [x for x in ENDPOINTS if x not in PRIMARY], "macro_secondary", ci, cfg))
    for strata, label in ((["mechanism"], "family"), (["dimension"], "dimension"),
                          (["mechanism", "dimension"], "family_dimension")):
        rows.extend(effects(dist, strata, ENDPOINTS, label, ci, cfg))
    for method in ["Single-cloud ranking", *METHODS]:
        limited = gap.loc[gap.method == method]
        for strata, label in ((["gap"], "gap"), (["gap", "mechanism"], "gap_family"),
                              (["gap", "dimension"], "gap_dimension")):
            metrics = GAP_ENDPOINTS if method == "MC-POS" else [
                "pairwise_accuracy", "stable_pairwise_accuracy", "brier_score", "probability_variance"]
            rows.extend(effects(limited, strata, metrics, label, ci, cfg, ranking_method=method))
    if not panel_index.reference_passed.all():
        passed = dist.loc[dist.reference_passed]
        rows.extend(effects(passed, [], ENDPOINTS, "passed_reference_sensitivity", ci, cfg, subset="passed"))
    adjusted(rows, ["scope", "method"]).to_csv(destination / "factorial_effects.csv", index=False)
    axial(dist, cfg, ci).to_csv(destination / "axis_contrasts.csv", index=False)
    ranking_contrasts(gap, ci).to_csv(destination / "ranking_method_contrasts.csv", index=False)
    json_write(destination / "analysis_manifest.json", dict(
        status="completed", panels=len(panel_index), distance_rows=len(dist), gap_rows=len(gap),
        complete_cells=len(sizes), seeds_per_cell=int(sizes.iloc[0]), reference_passed=int(panel_index.reference_passed.sum()),
        archive_faults_saved=len(list((destination / "failures").glob("*.json"))), design_sha256=data_fingerprint()))


if __name__ == "__main__":
    main()
