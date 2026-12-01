# 00 — Environment & Project Initialization Report

## 1. System & Hardware Environment

- **Project Path**: `/home/xyl001/zjy_work/FDG-Net` (standalone repository, zero dependency on `DistDF`)
- **OS / Platform**: `Linux-6.8.0-60-generic-x86_64-with-glibc2.39`
- **Python**: `3.10.14` (isolated `.venv` via `--system-site-packages`)
- **PyTorch / CUDA**: `torch 2.7.1+cu126`, `cuda_available=True`
- GPU 0: NVIDIA GeForce RTX 4090 (23.53 GiB VRAM)
- GPU 1: NVIDIA GeForce RTX 4090 (23.53 GiB VRAM)
- **Training GPU Assigned**: GPU 1 (`CUDA_VISIBLE_DEVICES=1`, dedicated idle RTX 4090)

## 2. Core Dependencies

| Package | Version |
|---|---|
| torch | 2.7.1+cu126 |
| numpy | 1.26.4 |
| scipy | 1.15.3 |
| scikit-learn | 1.7.2 |
| pandas | 2.2.3 |
| matplotlib | 3.5.3 |
| seaborn | 0.13.2 |
| PyYAML | 6.0.2 |
| tqdm | 4.67.1 |
| pytest | 9.2.0 |

## 3. Automated Test Verification

- Command: `.venv/bin/pytest -q`
- Exit Code: `0`
- Summary: `-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html`
- Coverage: All 16 required invariants plus cache-invalidation and baseline interface tests (31 test cases total across `tests/test_generators.py`, `tests/test_oracle_w1.py`, `tests/test_models_and_losses.py`, `tests/test_leakage_and_reproducibility.py`).
