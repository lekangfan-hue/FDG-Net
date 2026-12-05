"""Smoke-test and reproduce MC-POS phases in their prescribed order."""

import argparse
import subprocess
import sys

from .common import ROOT, add_arguments, check_history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    check_history()

    def run(module, *options):
        subprocess.run([sys.executable, "-m", "experiments.mc_pos_final." + module, *options], check=True, cwd=ROOT)
        check_history()

    subprocess.run([sys.executable, "-m", "pytest", "tests/mc_pos"], check=True, cwd=ROOT)
    device = ("--device", args.device)
    for phase in ("run_budget_allocation", "run_power_analysis", "run_confirmatory", "run_retrieval_diagnosis"):
        run(phase, "--smoke", *device)
        if not args.smoke:
            run(phase, *device)
    if not args.smoke:
        run("finalize")
        subprocess.run([sys.executable, "-m", "pytest"], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
