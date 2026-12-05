"""Check 4,096-draw reference stability on each E3 test panel and rescore embeddings."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch
import yaml

from fdgnet.training.trainer import resolve_device
from fdgnet.ucogl.distances import TrajectoryMapConfig, compute_pairwise_distances
from fdgnet.ucogl.oracle import _sample_mc_clouds_raw, build_ucogl_oracle
from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2.metrics.distance_uncertainty import safe_spearman
from fdgnet.v2_2_1.evaluation.geometry_metrics import compute_v221_geometry_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mechanisms", nargs="+")
    parser.add_argument("--study", choices=("e3_partitioned", "e3_fixed_epochs"), default="e3_partitioned")
    args = parser.parse_args()
    configs = PROJECT_ROOT / "configs/ucogl_final_validation"
    reports = PROJECT_ROOT / "reports/ucogl_final_validation"
    outputs = PROJECT_ROOT / "outputs/ucogl_final_validation"
    base = yaml.safe_load((configs / "e3_comparison.yaml").read_text())
    e1 = yaml.safe_load((configs / "e1_oracle.yaml").read_text())
    study = yaml.safe_load((configs / f"{args.study}.yaml").read_text())
    mode, metric = study["task_mode"], base["primary_metric"]
    m_ref = e1["m_ref_levels"][-1]
    trajectory = TrajectoryMapConfig(alphas=tuple(base["traj_alphas"]))
    device = resolve_device(base["project"]["device"])
    out = reports / ("e3_reference_sensitivity" if args.study == "e3_partitioned" else "e3_fixed_epochs_reference")
    out.mkdir(parents=True, exist_ok=True)
    for mechanism in args.mechanisms:
        source_manifest = reports / args.study / f"manifest_{mechanism}.json"
        deadline = time.monotonic() + 1800
        while not source_manifest.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError(f"E3 source run has not finished: {source_manifest}")
            time.sleep(10)
        manifest = json.loads(source_manifest.read_text())
        run_root = PROJECT_ROOT / manifest["run_directory"] / mechanism
        diagnostic = outputs / "runs/e3_reference_sensitivity" / manifest["source_fingerprint"][:16] / mechanism
        diagnostic.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        started = datetime.now(timezone.utc).isoformat()
        gates, scores = [], []
        oracle = build_ucogl_oracle(mechanism, mode, base["dataset"]["history_length"], base["dataset"]["prediction_length"])
        for ds in study["data_seeds"]:
            shard = diagnostic / f"ds_{ds}.npz"
            paths = sorted((run_root / f"ds_{ds}").glob("*/ts_*/metrics.json"))
            assert len(paths) == len(study["methods"]) * len(study["train_seeds"])
            metrics = json.loads(paths[0].read_text())
            distances = sorted((outputs / "cache").glob(f"{mechanism}_{mode}_ds{ds}_*_{metrics['dataset_hash'][:10]}.npz"))
            assert len(distances) == 1, distances
            with np.load(distances[0]) as arrays:
                xyz, conditions, posterior, groups, scales, low = (arrays[name] for name in (
                    "te_history_raw", "te_condition_raw", "te_posterior", "te_group_id", "scales", "te_dist"))
            i, j = np.triu_indices(len(groups), 1)
            same_group = groups[i] == groups[j]
            i, j = i[same_group], j[same_group]
            if not shard.exists():
                references = []
                for stream in (0, 1):
                    key = f"ucogl-e3-reference-4096|{mechanism}|{mode}|{ds}|{stream}"
                    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:16], "big")
                    cloud = _sample_mc_clouds_raw(oracle, xyz, conditions, posterior, m_ref, seed)
                    references.append(compute_pairwise_distances(cloud, scales, i, j, metric=metric, traj_cfg=trajectory, device=device))
                temp = shard.with_suffix(".incomplete.npz")
                np.savez_compressed(temp, a=references[0], b=references[1], i=i, j=j, group=groups)
                temp.replace(shard)
            with np.load(shard) as refs:
                first, second = refs["a"], refs["b"]
            target = (first + second) / 2
            rho = safe_spearman(first, second)
            relative = float(np.abs(first - second).mean() / max(np.abs(target).mean(), 1e-8))
            status = "CONVERGED" if rho >= e1["convergence_spearman_min"] and relative <= e1["convergence_rel_err_max"] else "REFERENCE_UNRESOLVED"
            common = {"mechanism": mechanism, "data_seed": ds, "reference_status": status, "M_per_stream": m_ref}
            gates.append({**common, "self_spearman": rho, "self_relative_error": relative,
                          "rho_512_vs_4096": safe_spearman(low[i, j], target), "within_group_pairs": len(i)})
            matrix = np.zeros((len(xyz), len(xyz)))
            matrix[i, j] = matrix[j, i] = target
            neighborhoods = (groups[:, None] == groups[None, :]) & ~np.eye(len(groups), dtype=bool)
            for path in paths:
                embedding = np.load(path.with_name("test_embeddings.npy"))
                method, seed = path.parent.parent.name, int(path.parent.name.removeprefix("ts_"))
                geom = compute_v221_geometry_metrics(embedding, matrix, groups, compute_local_w1=False)
                z = cdist(embedding, embedding)
                nearest = np.argsort(np.where(neighborhoods, z, np.inf), axis=1)[:, :3]
                local = np.take_along_axis(matrix, nearest, axis=1).mean()
                scores.append({**common, "method": method, "train_seed": seed,
                               "within_c_spearman": geom["within_c_spearman"], "within_c_local_dist@3": local})
            pd.DataFrame(gates).to_csv(out / f"{mechanism}_gate.csv", index=False)
            pd.DataFrame(scores).to_csv(out / f"{mechanism}_metrics.csv", index=False)
            print(f"[E3 reference] {mechanism} / {ds}: {status}, rho={rho:.4f}, error={relative:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        result = {"status": "completed", "source_fingerprint": manifest["source_fingerprint"], "M_per_stream": m_ref,
                  "start_utc": started, "end_utc": datetime.now(timezone.utc).isoformat(),
                  "base_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
                  "mechanism": mechanism, "data_panels": len(gates), "rows": len(scores),
                  "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  "archives": str(diagnostic.relative_to(PROJECT_ROOT))}
        (out / f"manifest_{mechanism}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
