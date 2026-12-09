# V2.3.2 交付与复现说明

| 工件 | 位置 |
|---|---|
| 论文证据链与结论 | [最终报告](FINAL_THEORY_VALIDATION.md) |
| 审计和原基准复现 | [01](01_DATA_AUDIT.md) |
| 有限 R 与 U/V 对照 | [02](02_FINITE_R_BIAS.md) |
| M/R 两层方差和配对效应 | [03](03_MR_VARIANCE_DECOMPOSITION.md) |
| 排序概率界及留出检验 | [04](04_RANKING_PROBABILITY_BOUND.md) |
| 近间隔、稳定子集与截断 | [05](05_NEAR_TIE_VALIDATION.md) |
| 五机制、矩和尾部范围 | [06](06_TAIL_BOUNDARY.md) |
| 运行配置和脚本 | [冻结配置](../../configs/V2.3.2/theory_validation.yaml) · [实现与单元测试](../../experiments/v2_3_2_theory_validation/) |
| 数据和日志 | [输出目录](../../outputs/V2.3.2/) · [清单](../../outputs/V2.3.2/manifest.json) · [日志](../../outputs/V2.3.2/logs/) |
| 论文图和可编辑数据 | [七组 PDF、PNG、CSV](../../outputs/V2.3.2/figures/) |

工程基线是 V2.3.1 的 `11aec35`，V2.3 原提交为 `109025e`。在 `v2.3.2-theory-validation` 分支使用项目已有 Python、PyTorch 和 CUDA 环境。运行命令中的 `python` 可替换为 FDG-Net 已安装虚拟环境的解释器。

```bash
python -m experiments.v2_3_2_theory_validation.run audit
python -m experiments.v2_3_2_theory_validation.run reproduce
python -m experiments.v2_3_2_theory_validation.run smoke --device cuda:0
python -m experiments.v2_3_2_theory_validation.run reconstruct --device cuda:0
python -m experiments.v2_3_2_theory_validation.run decomposition
python -m experiments.v2_3_2_theory_validation.run bounds
python -m experiments.v2_3_2_theory_validation.run tails
python -m experiments.v2_3_2_theory_validation.run analysis
python -m experiments.v2_3_2_theory_validation.run figures
python -m experiments.v2_3_2_theory_validation.verify
```

本次实际重建为两张 RTX 4090，各按互斥面板分片并行。双卡可用 `--workers 2 --worker 0 --device cuda:0` 和 `--workers 2 --worker 1 --device cuda:1` 同时重建，两者完成后执行 `run reconstruct --finalize`。已完成阶段自动复用。重建遇到中断时从已存面板继续，失败会记录在单独日志。其余统计阶段按阶段完成标记续跑，CSV 原子写入，未完成阶段可重新执行。

重建 NPZ 保存原始未截断平方 V，统计条目的轴为 20×24×5×28；观测对角贡献和非对角均值的轴为 20×24×5×8。逐三元组分量 NPZ 中的负历史估计和所有原始数据种子均保留。所有推断以 20 个独立种子为单位。对同一数据种子跨预算保持配对，95% 区间使用 2,000 次重采样，检验使用精确符号翻转和 Holm 校正。
