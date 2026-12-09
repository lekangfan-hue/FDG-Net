# FDG-Net V2.3.1 与 V2.4 交付索引

| 交付 | 文档和数据 |
|---|---|
| 结论 | [V2.3.1 综合报告](V2.3.1_ROBUSTNESS_REPORT.md) |
| EM | [EM 敏感性](EM_SENSITIVITY.md) · [配置、日志、逐种子数据及原始面板](../../outputs/V2.3.1/em/) |
| Oracle | [Oracle 参考误差](ORACLE_REFERENCE_SENSITIVITY.md) · [阶梯、日志、原始参考块和逐种子结果](../../outputs/V2.3.1/oracle/) |
| 计算预算 | [等计算预算](COMPUTE_BUDGET_COMPARISON.md) · [实际计时、匹配表、原始打分与逐种子结果](../../outputs/V2.3.1/budget/) |
| 运行 | [V2.3.1 配置](../../configs/V2.3.1/robustness.yaml) · [实验代码](../../experiments/v2_3_1_robustness/) |
| L/M/R | [变量定义](../V2.4/V2.4_VARIABLE_SEMANTICS.md) · [桥接设计和审计](../V2.4/V2.4_LMR_BRIDGE_DESIGN.md) · [设计配置](../../configs/V2.4/lmr_bridge_design.yaml) |

## 可复现运行

使用基于 `109025e62c3b98587cece5816fe245f602d8bf8f` 的 `v2.3.1-robustness-lmr-design` 分支。原始 V2.3 面板随基线提供。以下为两张 GPU 的运行顺序，所有统计命令在对应原始阶段完成后运行。原始面板、计时设置及同名 JSON 都保存好后才能安全复用。需要重新测量时，可在保留当前归档的独立工作树中运行。计时阶段使用空闲设备。

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
.venv/bin/python -m experiments.v2_3_1_robustness.em --device cuda:0
.venv/bin/python -m experiments.v2_3_1_robustness.oracle --device cuda:1
.venv/bin/python -m experiments.v2_3_1_robustness.budget --profile cuda:1
.venv/bin/python -m experiments.v2_3_1_robustness.budget --device cuda:1
.venv/bin/python -m experiments.v2_3_1_robustness.analysis em
.venv/bin/python -m experiments.v2_3_1_robustness.analysis oracle
.venv/bin/python -m experiments.v2_3_1_robustness.analysis budget
.venv/bin/python -m experiments.v2_3_1_robustness.synthesis
.venv/bin/python -m experiments.v2_3_1_robustness.verify
```

EM 可用 `--workers 6` 和互斥的 `--worker 0` 到 `--worker 5` 在六个进程续跑。执行本轮实验时每个 EM 分片使用一个 BLAS 线程。单 GPU 复现可改用同一设备按序运行。时间匹配由目标 GPU 上的实际计时确定，设备和系统负载会影响协议 C 的配置。

## 原始归档结构

- `em/panels` 的 NPZ 是各变体的拟合权重、残差、步骤数和变动的距离数组。有变化的距离按 \(M\) 存成 \([R\text{ levels},B,\text{clouds},\text{pairs}]\)。同行 JSON 的 `stored_distances` 映射到 NPZ 内的数组名，也可指向相同的 V2.3 基线结果。
- `oracle/panels` 保存确定性积分平方量或两条流的逐块 U-statistic、随机根和达门槛尝试。每层级按对应前缀块复算。
- `budget/panels` 保存协议 B 和 C 每个历史重复的池化 Hard 距离。协议 A 及各协议共享的三种多云方法在 V2.3 归档中。`budget/timings` 保存计时、真实 `cdist` 调用形状、GPU 分配峰值与预热。
- CSV 和压缩 CSV 每行均保留数据种子、配置与所用主面板。校准的独立第五云随 V2.3 基线保存。

补充分析使用同一环境运行 `python -m experiments.v2_3_1_robustness.completion`。它读取既存归档，并生成精确检验、逐参考级分桶指标和图表。范围见 [综合报告](V2.3.1_ROBUSTNESS_REPORT.md)。
