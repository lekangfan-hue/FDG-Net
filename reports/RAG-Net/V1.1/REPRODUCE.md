# V1.1 复现与数据字典

原运行使用 Python 3.10.14、PyTorch 2.7.1+cu126、NumPy 1.26.4 和物理卡 0 上的 RTX 4090。从本地分支 `rag-net-v1.1-u-variance-attribution` 进入仓库根目录。正式运行代码和配置冻结提交是 `bd22be4e872159e1794f79f93bdd8752b9225f56`。先导的训练源码、测试和配置与该提交逐文件 SHA-256 一致。

## 复核现有归档

本机保留每组原始数组与模型。以下第一条分析命令重新核对归档、生成统计表和图，并更新运行清单的时间。单独使用第二条命令可直接从已有测试嵌入复核准确率和显著性。分析脚本以同一训练版本、全部参考有效为前提。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
rag_python=../FDG-Net/.venv/bin/python
"$rag_python" -Bu -m experiments.rag_net_variance_attribution.analyze
"$rag_python" -Bu -m experiments.rag_net_variance_attribution.crosscheck
```

## 从头运行

在干净、独立的工作树中复现。当前版本使用基线和相邻工作树的历史清单确定未占用的种子，复现实验沿用归档的 [种子审计结果](../../../outputs/RAG-Net/V1.1/u_variance_attribution/seed_audit.json)。先执行以下命令，再执行上面的两条分析命令。原运行将正式数据种子按序分成六个互斥的进程分片，单进程也可按升序复现相同设计。复现时提交号和耗时等运行元数据随环境变化。

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
rag_python=../FDG-Net/.venv/bin/python
"$rag_python" -Bu -m pytest -p no:cacheprovider -vv tests/test_rag*.py \
  tests/test_em_replicate_independence.py tests/test_nested_variance_unbiasedness.py \
  experiments/v2_3_2_theory_validation/tests.py
"$rag_python" -Bu -m experiments.rag_net_variance_attribution.run --pilot
"$rag_python" -Bu -m experiments.rag_net_variance_attribution.run
```

已完成的分组由 `run.json` 标识，重入时先校验文件签名。先导额外完整重放七方法和两个模型种子，正式次数只统计 1301–1330。

## 归档字段

- `replicates/<seed>/train.npz` 保存历史、工况、标准化尺度、全部未截断 U 间隔、完整均值标签、每个锚点的三元组索引和七方法权重。权重形状为 120 × 1 × 168。用 `triples[0]==i` 选出锚点 i 的 21 个权重。`history` 和 `future` 是原始分量，`h`、`f` 是它们对均值方差的带符号贡献，`mean_variance` 是直接估计的完整均值方差。`shuffle_roots` 三列依次对应完整、历史、未来权重。
- `gradients.npz` 保存第一步 AdamW 更新前按参数顺序展平的梯度。按模型种子与方法索引，和测试嵌入命名相同。`gradients.csv` 中相对 L2 差的分母是对照方法的梯度范数。
- `steps.csv` 保存每步更新与训练损失。总表 `training_log.csv` 按模型与轮汇总。`runs.csv` 保存初始化、末态、批次顺序、预算和模型文件哈希。`<method>_<model_seed>.pt` 保存末轮模型参数。
- `reference.npz` 和 `reference.json` 保存独立参考、方向间隔、分桶、稳定掩码、检查结果与随机根。`embeddings.npz` 和 `panel_metrics.csv` 保存预测及 20 个面板的逐模型成绩。
- `anchor_diagnostics.csv` 保留每个锚点内三类权重各自的矩、ESS、不同值个数和置换变化数。排序后规约权重以消除浮点求和顺序差异。若整面板权重不变，生成器会中止。恒定锚点保留在原面板分母中。原始权重值也可按以上三元组下标在本机直接提取。
- `run.json` 包含训练代码和配置摘要、数据角色、内容校验值及每个文件的 SHA-256。Git 保存分组回执、统计表、图表和报告。数组、检查点和逐组中间文件保留于本地实验目录。

## 运行记录

1. 回归测试初次执行时，检查点重载与参照路径分别在关闭和开启梯度时计算，导致最大绝对差约 8.94 × 10⁻⁸。将两侧统一到正式评估使用的无梯度模式后，保持逐元素相等的判据，全套通过。
2. 先导训练仍在运行时一次提前读取回执，文件尚未生成。训练退出后重新核验成功。检查点、模型、参考和训练次数均按最终回执计数。
3. 先导归档分析时发现 NPZ 改变了间隔数组的内存布局，均值重算最大差约 5.55 × 10⁻¹⁷。读取时恢复原来的三元组优先布局，方差与权重逐元素复算。先导绘图首次调用向直方图传入了无效宽度，删除该参数后五张图均可导出。以上读取与绘图修订只涉及分析流程。
