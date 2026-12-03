#!/usr/bin/env bash
set -euo pipefail
cd ~/zjy_work/FDG-Net
.venv/bin/pytest -q tests/test_*.py tests/v2/ tests/v2_1/ tests/v2_2/
PYTHONPATH=. .venv/bin/python experiments/v2_2/run_statistical_audit.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python experiments/v2_2/run_mc_convergence.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python experiments/v2_2/run_history_identifiability.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python experiments/v2_2/run_uncertainty_ranking.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python experiments/v2_2/run_sample_efficiency.py
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python experiments/v2_2/run_distribution_retrieval.py
PYTHONPATH=. .venv/bin/python experiments/v2_2/generate_v22_report.py
