"""Prospective seed-level power scenarios from historical paired dispersion."""

import argparse
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import nct, t
from .common import add_arguments, check_history, effective, metadata, timestamp, write_csv, write_json, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    cfg, output, device = effective(args)
    check_history()
    started, clock = timestamp(), perf_counter()
    paths = (ROOT / "reports/ucogl_final_validation/e3_reference_sensitivity").glob("*_metrics.csv")
    raw = pd.concat(map(pd.read_csv, paths), ignore_index=True)
    paired = raw.pivot(index=["mechanism", "data_seed", "train_seed"], columns="method", values="within_c_spearman")
    mean_d = (paired.A2_soft_bce - paired.A1_repeat_hard_bce).groupby("data_seed").mean()
    calibration = float(mean_d.std(ddof=1))
    rows = []
    for n in (10, 15, 20, 25, 30, 40, 60):
        for effect in (.01, .02, .03, .05):
            for sd in sorted({calibration, .03, .05, .08}):
                for alpha in (.05, .05/8):
                    critical = t.ppf(1 - alpha/2, n - 1)
                    noncentrality = np.sqrt(n) * effect / sd
                    power = nct.sf(critical, n-1, noncentrality) + nct.cdf(-critical, n-1, noncentrality)
                    rows.append({"data_seeds": n, "effect_spearman": effect, "cluster_sd": sd,
                                 "alpha": alpha, "paired_t_power": power, "sign_flip_min_p": 2**(1-n)})
    path = output / "statistics"
    write_csv(path / "prospective_power.csv", rows)
    write_json(path / "power_manifest.json", metadata(cfg, device, started, perf_counter()-clock,
                                                      historical_cluster_sd=calibration, historical_data_seeds=len(mean_d),
                                                      planned_seeds=20, minimum_initial_seeds=10,
                                                      assumptions="Normal paired cluster effects; scenarios do not give exact-test power",
                                                      status="completed"))


if __name__ == "__main__":
    main()
