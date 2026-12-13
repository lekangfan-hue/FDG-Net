"""Estimate only numerical scale constants on a held-out training seed."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing as mp
import numpy as np
import torch
from fdgnet.rag_net.reliability import fit_scale
from experiments.v2_3_finite_sample_geometry.oracle import panel
from experiments.v2_3_finite_sample_geometry.estimation import pair_to_triplets
from .repeat import compute
from .common import CFG, ALLOC, OLD, REL, SPEC, NAMES, digest, write_json, utc, git


def run(key):
    family, dim = key
    seed = CFG["scale_seed"]
    assert seed not in {v["data_seed"] for v in NAMES.values()}
    bank = panel(family, dim, seed, OLD)
    _, left, right = pair_to_triplets(bank.pairs, OLD["contexts"])
    data = compute(bank, left, right, torch.device("cuda:0"))
    if not data["em_converged"].all():
        raise RuntimeError("Calibration EM did not converge")
    return data["means"]


def main():
    assert "4090" in torch.cuda.get_device_name(0)
    keys = list(product(CFG["mechanisms"],CFG["dimensions"]))
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        arr = np.stack(list(pool.map(run, keys)))
    means, variances = arr.mean(2), arr.var(2,ddof=1) / arr.shape[2]
    scales = [vars(fit_scale(means[:,i],variances[:,i],CFG["eps_factor"])) for i in range(len(ALLOC))]
    REL.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(REL/"scale_training.npz", means=means, variances=variances, allocation=ALLOC, keys=keys)
    write_json(REL/"scales.json", dict(seed=CFG["scale_seed"], allocation=ALLOC, scales=scales,
               device=torch.cuda.get_device_name(0), config_sha=digest(SPEC), sha=git("rev-parse","HEAD"), end=utc()))


if __name__ == "__main__":
    main()
