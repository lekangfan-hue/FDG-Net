"""Master V2 runner executing Smoke -> Phase 2A Pilot -> Phase 2B Pilot -> Figures -> Reports."""

from __future__ import annotations

import subprocess
import sys

from fdgnet.utils.config import PROJECT_ROOT


def _run(cmd: list[str]) -> None:
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    py = sys.executable
    _run([py, "-m", "pytest", "-q", "tests/v2/"])
    _run([py, "-m", "pytest", "-q", "tests/test_*.py"])
    _run([py, "experiments/v2_history_conditioned/run_phase2a.py", "--smoke"])
    _run([py, "experiments/v2_history_conditioned/run_phase2a.py"])
    _run([py, "experiments/v2_history_conditioned/run_phase2b.py"])
    _run([py, "experiments/v2_history_conditioned/visualize_results.py"])
    _run([py, "experiments/v2_history_conditioned/generate_report.py"])


if __name__ == "__main__":
    main()
