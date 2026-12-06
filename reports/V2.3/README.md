# FDG-Net V2.3

| 交付 | 路径 |
|---|---|
| 冻结基线和代码审计 | [代码审计](V2.3_CODE_AUDIT.md) · [Git 对象清单](baseline_code_inventory.tsv) |
| 小规模正式诊断和核验 | [P0 报告](V2.3_P0_GAP_DIAGNOSTICS.md) · [P0 数据](../../outputs/V2.3/p0/) · [M/R 隔离核验](../../outputs/V2.3/isolation_audit.json) |
| 实验和配置 | [代码](../../experiments/v2_3_finite_sample_geometry/) · [完整网格](../../configs/V2.3/factorial.yaml) · [P0 配置](../../configs/V2.3/p0.yaml) |
| 全部原始面板和运行记录 | [面板目录](../../outputs/V2.3/factorial/panels/) · [面板索引](../../outputs/V2.3/factorial/panel_index.csv) · [参考收敛诊断](../../outputs/V2.3/factorial/reference_attempts.csv) · [参考间隔诊断](../../outputs/V2.3/factorial/reference_gaps.csv) |
| 独立种子指标 | [单云距离与排序](../../outputs/V2.3/factorial/distance_by_seed.csv) · [间隔和方法](../../outputs/V2.3/factorial/gaps_by_seed.csv) · [校准分箱](../../outputs/V2.3/factorial/calibration_by_seed.csv) · [A 的原始种子行](../../outputs/V2.3/factorial/A_M_axis_by_seed.csv) · [B 的原始种子行](../../outputs/V2.3/factorial/B_R_axis_by_seed.csv) |
| 配对效应与置信区间 | [完整析因系数](../../outputs/V2.3/factorial/factorial_effects.csv) · [A/B 端点差](../../outputs/V2.3/factorial/axis_contrasts.csv) · [监督方法配对对照](../../outputs/V2.3/factorial/ranking_method_contrasts.csv) |
| 论文图与数值 | [十组 PDF、PNG 和配套 CSV](../../outputs/V2.3/figures/) |
| 结论和适用边界 | [最终报告](V2.3_FINAL_REPORT.md) |

## 复现

从基于 `84bff203` 的 `v2.3-finite-sample-geometry` 分支根目录，用已装好 PyTorch、NumPy、SciPy、pandas 和 Matplotlib 的项目 Python 环境执行。下面的运行器默认使用 CUDA。两张 GPU 的全网格进程可在各自终端并行启动，分析在两个进程完成且保存后启动。

```bash
.venv/bin/python -m experiments.v2_3_finite_sample_geometry.run p0 --device cuda:0
.venv/bin/python -m experiments.v2_3_finite_sample_geometry.run isolation
.venv/bin/python -m experiments.v2_3_finite_sample_geometry.run factorial --workers 2 --worker 0 --device cuda:0
.venv/bin/python -m experiments.v2_3_finite_sample_geometry.run factorial --workers 2 --worker 1 --device cuda:1
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m experiments.v2_3_finite_sample_geometry.analysis
.venv/bin/python -m experiments.v2_3_finite_sample_geometry.figures
```

单 GPU 用 `--workers 1 --worker 0 --device cuda:0` 取代两条全网格命令。面板通过设计指纹、文件和 JSON 元数据判断是否已保存。相同配置可以续跑。用版本控制保存代码和运行配置后，另存每个 `outputs/V2.3` 下的运行记录和复现实证工件。

## 面板文件

单个 `{family}_d{dimension}_s{seed}.npz` 保存 8 个固定上下文、28 对参考距离、168 个三元组的参考间隔与总体方向概率，以及所有 20 个预算下的重复估计。`distance` 的轴为预算、独立历史面板、未来云、距离对，形状是 `[20,24,5,28]`。`hard_pooled` 为 `[20,24,28]`。`fitted_weights` 和 `em_last_change` 的索引由 `M_levels` 给出。每个未来阶段在固定的轨迹随机根下重建，原始距离数组已含计算监督概率及重复方差所需的各次云结果。轨迹和辅助历史原序列由保存的随机根和配置重建。同行 JSON 保存 Oracle fixture、数值参考尝试、硬件和时间。
