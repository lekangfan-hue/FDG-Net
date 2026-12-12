"""Run formal V2.3 P0, verify the design, then produce paired factorial archives."""

import argparse
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import torch

from fdgnet.mc_pos.soft_ordinal import half_vote
from experiments.mc_pos_final.stats import table
from .design import OUT, REPORT, config, data_fingerprint, git, grid, json_write, protect_history, save_archive, utc
from .estimation import calculate, feature_from_repeat_gaps, margins, pair_to_triplets
from .metrics import summarize_cell
from .oracle import _mc_unbiased_squared, panel, reference, role_seed


def archive_layout(bank):
    triples, left, right = pair_to_triplets(bank.pairs, len(bank.histories))
    return {
        "histories": bank.histories, "conditions": bank.conditions, "oracle_weights": bank.true_weights,
        "scales": bank.scales, "pair_i": bank.pairs[0], "pair_j": bank.pairs[1],
        "triplets": triples, "triplet_left": left, "triplet_right": right,
    }


def capture(family, dimension, seed, cfg, allocations, device, out, *, calibration=False, crosscheck=False):
    output = out / f"{family}_d{dimension}_s{seed}.npz"
    stamp = output.with_suffix(".json")
    fingerprint = data_fingerprint()
    if output.is_file() and stamp.is_file() and json.loads(stamp.read_text())["design_sha256"] == fingerprint:
        return output
    started, clock = utc(), perf_counter()
    device = torch.device(device)
    if device.type == "cuda":
        torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    bank = panel(family, dimension, seed, cfg)
    data = archive_layout(bank)
    attempts = []
    check = None
    if not calibration:
        target, streams, uncertainty, trial_squares, attempts = reference(bank, cfg, device)
        true_gap = margins(target, data["triplet_left"], data["triplet_right"])
        data.update(reference_distance=target, reference_streams=streams, reference_half_difference=uncertainty,
                    reference_attempt_squared=trial_squares, oracle_gap=true_gap,
                    oracle_order_probability=half_vote(true_gap))
        if crosscheck and family in ("gaussian", "gaussian_mixture"):
            cross = _mc_unbiased_squared(bank, cfg["reference"]["draws_per_stream"][0], device)
            data["analytic_crosscheck_mc_squared"] = cross
            check = float(np.abs(np.sqrt(np.maximum(cross.mean(axis=0), 0))-target).mean())
    data.update(calculate(bank, cfg, allocations, device, calibration=calibration))
    save_archive(output, **data)
    json_write(stamp, {"mechanism": family, "dimension": dimension, "data_seed": seed, "start_utc": started,
                       "elapsed_seconds": perf_counter()-clock, "git_commit": git("rev-parse", "HEAD"),
                       "design_sha256": fingerprint, "fixture": bank.oracle.spec.to_dict(),
                       "reference_attempts": attempts, "analytic_crosscheck_mae": check,
                       "EM_above_tolerance": int((data["em_last_change"] > cfg["EM"]["tolerance"]).sum()),
                       "EM_unconverged_replicates": int((~data["em_converged"]).sum()),
                       "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                       "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                       "torch": torch.__version__, "python": platform.python_version(), "numpy": np.__version__})
    return output


def calibration_slope(calibration_files, cfg):
    x, y = [], []
    count = cfg["vote_clouds"]
    for filename in calibration_files:
        with np.load(filename) as raw:
            gap = margins(raw["distance"], raw["triplet_left"], raw["triplet_right"])
        x.append(feature_from_repeat_gaps(gap[:, :, :count], cfg).ravel())
        y.append(half_vote(gap[:, :, count:]).mean(axis=-2).ravel())
    x, y = np.concatenate(x).astype(float), np.concatenate(y).astype(float)

    def objective(slope):
        z = slope*x
        return float(np.mean(np.logaddexp(0,z)-y*z))

    fitted = minimize_scalar(objective, bounds=(0, 10), method="bounded")
    if not fitted.success:
        raise RuntimeError(f"Could not fit the P0 Soft-BCE slope: {fitted.message}")
    return dict(slope=float(fitted.x), soft_BCE=float(fitted.fun), n_soft_targets=len(x))


def process(files, cfg, slope, destination):
    products = ([], [], [])
    for path in sorted(files):
        stamp = json.loads(path.with_suffix(".json").read_text())
        identity = {k: stamp[k] for k in ("mechanism", "dimension", "data_seed")}
        identity["reference_passed"] = stamp["reference_attempts"][-1]["passed"]
        with np.load(path) as zipped:
            raw = {k: zipped[k] for k in ("allocation", "histories", "triplet_left", "triplet_right", "distance", "hard_pooled",
                                          "reference_streams", "reference_distance", "pair_i", "pair_j")}
        for index in range(len(raw["allocation"])):
            for full, item in zip(products, summarize_cell(raw, index, identity, cfg, slope)):
                full.extend(item)
    files = ("distance_by_seed.csv", "gaps_by_seed.csv", "calibration_by_seed.csv")
    frames = [pd.DataFrame(rows) for rows in products]
    for name, frame in zip(files, frames):
        temp = destination / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(destination/name)
    return frames


def p0(cfg, stage, device):
    dst = OUT / "p0"
    allocations = [tuple(x) for x in stage["pairs"]]
    started, clock = utc(), perf_counter()
    train = []
    for family, seed in product(cfg["mechanisms"], stage["calibration_seeds"]):
        train.append(capture(family, stage["dimension"], seed, cfg, allocations, device, dst/"calibration",
                             calibration=True))
        print(f"[P0 calibration] {family}/{seed}", flush=True)
    fitted = calibration_slope(train, cfg)
    fitted["calibration_seeds"] = stage["calibration_seeds"]
    json_write(dst/"soft_bce_calibration.json", fitted)
    diagnostic = []
    for family, seed in product(cfg["mechanisms"], stage["diagnostic_seeds"]):
        diagnostic.append(capture(family, stage["dimension"], seed, cfg, allocations, device, dst/"panels", crosscheck=True))
        print(f"[P0 diagnosis] {family}/{seed}", flush=True)
    dist, gap, _ = process(diagnostic, cfg, fitted["slope"], dst)
    baseline = gap[(gap["M"]==128) & (gap["R"]==128)]
    columns = ["pairwise_error", "stable_pairwise_accuracy", "kendall", "spearman", "brier_score", "ece", "probability_variance"]
    scores = baseline.groupby(["gap", "method"])[columns].mean().reset_index()
    effects = dist.groupby(["M","R"])[["distance_bias","distance_variance","mc_pos_probability_variance","brier_score"]].mean().reset_index()
    ref_pass = dist[["mechanism","data_seed","reference_passed"]].drop_duplicates().reference_passed
    (REPORT/"V2.3_P0_GAP_DIAGNOSTICS.md").write_text(
        "# V2.3 P0 真实距离间隔诊断\n\n"
        f"维度 4，五机制及三个诊断数据种子，基准 M=128、R=128。{int(ref_pass.sum())}/{len(ref_pass)} 个面板通过参考门槛。"
        "保留所有面板，另列局部参考方向稳定的三元组。分桶由固定参考距离间隔定义。"
        "Brier 和 ECE 用与预测云分离的第五个有限云符号评价，概率方差按独立历史面板计算。"
        f"两个隔离校准种子的 Soft-BCE 斜率为 {fitted['slope']:.4f}。\n\n"
        + table(scores, ["gap","method",*columns]) + "\n\n"
        + table(effects, list(effects.columns)) + "\n\n"
        "这是一项事先指定的小规模机制诊断。完整网格保留所有预定预算和种子。\n\n"
        "[原始数据](../../outputs/V2.3/p0/panels/) · [每种子距离](../../outputs/V2.3/p0/distance_by_seed.csv) · "
        "[每种子、间隔及方法结果](../../outputs/V2.3/p0/gaps_by_seed.csv)\n", encoding="utf-8")
    json_write(dst/"manifest.json", dict(status="completed", panels=len(diagnostic), calibration_panels=len(train),
                                        started_utc=started, elapsed_seconds=perf_counter()-clock, design_sha256=data_fingerprint()))


def isolate(cfg, stage):
    record = json.loads((OUT/"p0/manifest.json").read_text())
    assert record["design_sha256"] == data_fingerprint() and record["status"] == "completed"
    assert not set(stage["calibration_seeds"]).intersection(stage["diagnostic_seeds"])
    assert max(stage["calibration_seeds"] + stage["diagnostic_seeds"]) < cfg["first_seed"]
    roots, count = set(), 0
    for file in sorted((OUT/"p0/panels").glob("*.npz")):
        meta = json.loads(file.with_suffix(".json").read_text())
        key = (meta["mechanism"], meta["dimension"], meta["data_seed"])
        with np.load(file) as raw:
            saved = set(map(str, raw["history_stream_roots"])) | set(map(str, raw["future_stream_roots"].ravel()))
            assert len(saved) == cfg["contexts"]*(1+cfg["B"]) and not roots.intersection(saved)
            assert raw["distance"].shape[:3] == (len(stage["pairs"]), cfg["B"], cfg["vote_clouds"]+1)
            assert np.array_equal(raw["allocation"], stage["pairs"])
            assert raw["oracle_weights"].shape == (cfg["contexts"], 3)
            assert set(map(tuple, raw["allocation"])) <= set(grid(cfg))
            assert np.all(raw["fitted_weights"] >= 0) and np.allclose(raw["fitted_weights"].sum(axis=-1), 1)
            assert np.array_equal(raw["oracle_order_probability"], half_vote(raw["oracle_gap"]))
        control = {str(role_seed(key, role)) for role in ("context", "normalization", "distance_reference")}
        assert not saved.intersection(control)
        roots.update(saved)
        count += 1
    assert count == len(cfg["mechanisms"])*len(stage["diagnostic_seeds"])
    protect_history()
    json_write(OUT/"isolation_audit.json", {"status":"passed", "panels":count, "unique_history_future_roots":len(roots),
                                           "design_sha256":data_fingerprint(), "stage":"post-P0 / before factorial",
                                           "validated":"fixed targets and context for all cells, separate roles, disjoint calibration and confirmation seeds, B vs R dimensions"})


def factorial(cfg, args):
    stage = OUT / "factorial"
    evidence = json.loads((OUT/"isolation_audit.json").read_text())
    assert evidence["status"] == "passed" and evidence["design_sha256"] == data_fingerprint()
    results, failures = [], []
    start = utc()
    jobs = list(product(range(cfg["first_seed"], cfg["last_seed"]+1), cfg["mechanisms"], cfg["dimensions"]))
    for index, (seed, family, dimension) in enumerate(jobs):
        if (index + seed - cfg["first_seed"]) % args.workers != args.worker:
            continue
        try:
            output = capture(family, dimension, seed, cfg, grid(cfg), args.device, stage/"panels")
            results.append(str(output.relative_to(OUT)))
            status = json.loads(output.with_suffix(".json").read_text())
            print(f"[factorial worker {args.worker}] #{len(results)} {family}/D{dimension}/seed{seed} "
                  f"ref={status['reference_attempts'][-1]['passed']} {status['elapsed_seconds']:.1f}s", flush=True)
        except Exception:
            recorded = dict(family=family, dimension=dimension, seed=seed, error=traceback.format_exc(), time=utc())
            failures.append(recorded)
            json_write(stage/"failures"/f"{family}_d{dimension}_s{seed}_{len(failures)}.json", recorded)
            print(recorded["error"], flush=True)
    protect_history()
    json_write(stage/f"worker_{args.worker}.json", dict(started_utc=start, end_utc=utc(), panels=len(results),
                                                        failures=failures, design_sha256=data_fingerprint()))
    if failures:
        raise RuntimeError(f"Worker {args.worker} has {len(failures)} saved failures")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("p0", "isolation", "factorial"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers:
        parser.error("A worker must be in [0, workers)")
    protect_history()
    cfg, stage = config("factorial"), config("p0")
    if args.phase == "p0":
        p0(cfg, stage, args.device)
    elif args.phase == "isolation":
        isolate(cfg, stage)
    else:
        factorial(cfg, args)


if __name__ == "__main__":
    main()
