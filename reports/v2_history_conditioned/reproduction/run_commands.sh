#!/usr/bin/env bash
set -euo pipefail
cd ~/zjy_work/FDG-Net
.venv/bin/pytest -q tests/v2/
.venv/bin/pytest -q tests/test_*.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_history_conditioned/run_phase2a.py --smoke
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_history_conditioned/run_phase2a.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_history_conditioned/run_phase2b.py
PYTHONPATH=. .venv/bin/python experiments/v2_history_conditioned/visualize_results.py
PYTHONPATH=. .venv/bin/python experiments/v2_history_conditioned/generate_report.py
