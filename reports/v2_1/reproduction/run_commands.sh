#!/usr/bin/env bash
set -euo pipefail
cd ~/zjy_work/FDG-Net
.venv/bin/pytest -q tests/test_*.py tests/v2/ tests/v2_1/
.venv/bin/python experiments/v2_1/run_mc_convergence.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_1/run_confirmatory.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_1/run_loss_ablation.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_1/run_token_ablation.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/v2_1/run_higher_order_oracle.py
PYTHONPATH=. .venv/bin/python experiments/v2_1/generate_report.py
