# FSV 复原、续跑与核验

原始工作树为 /home/xyl001/zjy_work/FDG-Net-fsv。核心基线 f0c36094d54bd3ecbf382c37a59415945a378a89。核心配置与训练在 bfcc4eeae7df854c994eb50aefae21efb7d4e3d4 冻结。统计精确格点修订为 4ab8d5f，核心报告在 3b17e44 提交。扩展沿用固定编码器、监督和步数。真实数据最终生成与评分实现见 f793337。训练、推断和模拟组件的当前摘要与数据及模型逐文件索引见 [artifacts.csv](../../results/fsv/manifests/artifacts.csv)，环境及索引 SHA-256 见 [complete.json](../../results/fsv/manifests/complete.json)。

## 使用已有工件

Git 保留源码、表格、论文图、阶段报告、冻结协议、哈希索引和日志。results/fsv/raw 只在实验机保存。复制索引 local=True 的条目到相同相对路径后，从仓库根目录核对。核验器只读，缺失或哈希不符会中止。

```bash
export PYTHON=../FDG-Net/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$PYTHON" -m experiments.fsv.bundle --verify
```

## 从源重算

在另一干净工作树中执行以下步骤，保留已有实验目录。使用上文相同的环境变量和两个可用的 4090。旧证据复算需要同级 FDG-Net-rag-net-v1.1 和 FDG-Net-phase6 工作树中的二进制归档，可直接使用已提交历史复算结果。seeds 模块仅用于首次检查候选区间，重放时沿用已提交清单。仅使用逻辑模型种子推断，不依赖并发顺序。

```bash
set -e
d=experiments/fsv
out=results/fsv
mkdir -p "$out/raw" "$out/log"
"$PYTHON" -m pytest -p no:cacheprovider -vv tests/test_rag*.py tests/test_hierarchical_attribution.py \
  tests/test_em_replicate_independence.py tests/test_nested_variance_unbiasedness.py \
  experiments/v2_3_2_theory_validation/tests.py tests/fsv
"$PYTHON" -m experiments.fsv.run risk,main --seeds 1500
bash "$d/launch.sh" risk
"$PYTHON" -m experiments.fsv.risk
"$PYTHON" -m experiments.fsv.risk_extra
bash "$d/launch.sh" main,B,C
"$PYTHON" -m experiments.fsv.evaluate
"$PYTHON" -m experiments.fsv.audit
"$PYTHON" -m experiments.fsv.cost
"$PYTHON" -m experiments.fsv.plots
```

先核对核心阶段证据后执行扩展。首次运行先对 1501、M=8 的样本池和 8/8 训练评估资源并复用回执。grid 入口对全部其他预算调用相同接口。每个 M 先建立多 R 共享缓存，切勿用原单格 run 入口直接生成缺失的网格样本。每个种子正式结果保存在独立目录，每份回执在全部相关文件写好后生成。已完成的训练或采样组按 SHA-256 跳过，受损回执会中止。中断后复用同一命令。每次只允许一个进程负责同一数据种子。

```bash
bash "$d/expand.sh"
"$PYTHON" -m experiments.fsv.boundary
"$PYTHON" -m experiments.fsv.strata
"$PYTHON" -m experiments.fsv.check_grid
"$PYTHON" -m experiments.fsv.plots boundary
"$PYTHON" -m experiments.fsv.fetch
"$PYTHON" -m experiments.fsv.forecast_data
for seed in 126001 126002 126003 126004 126005; do
    "$PYTHON" -m experiments.fsv.forecast "$seed"
done
"$PYTHON" -m experiments.fsv.forecast_eval
"$PYTHON" -m experiments.fsv.real_audit
```

原始运行使用两个 GPU、十个合成数据进程，CPU 每个下游进程一个线程。重放耗时、PDF 时间元数据、并行进程峰值等可变化。来源镜像内容变更时 fetch 会拒绝替换归档。新的独立重放应比较嵌入、状态、教师与指标，不能把原始哈希当作不同环境下的运行时间保证。

## 数据字典

- raw/1501 到 raw/1530 每组保留 context、oracle、A/B/C32_32 以及八个增量预算的 NPZ 及回执。训练为索引 0–119，验证 120–124，测试 125–144。每个分段依配置的五个机制顺序排列。三元组由 base.Q 的 i、j、k 定义，J、K 对应上三角距离列。教师 U、V 的轴为面板、B、C、28 个点对。y 是方向，votes 是平均符号，variance 是估计均值的方差，naive 忽略共享项，rel、boot、w 是 M6、M7、M8 权重。signals.npz 包含三个世界估计的 WSS 和正误训练质量。按面板保留全部锚点，汇总按单个锚点编号等权。
- raw/种子/预算或省略机制/方法_模型种子 包含 pt 参数、NPZ 的 z、loss、order 和 JSON 摘要。实际状态摘要另行核对。检验使用数据种子，每个优化模型的 160 步损失在底层文件，核心还汇总到 training_losses.csv。成本表区分合成生成、模型更新与评估。peak_gpu_mb 是进程内 PyTorch 已分配显存峰值，peak_rss_mb 是进程驻留集峰值。并行进程秒不能解释为端到端耗时。
- real/数据集/samples.npz 包含原始切片索引、标准化历史、实际未来 observed_targets、训练几何估计和概率教师均值。模型 CSV 按起报时间逐行计分，保留所有种子与时间段。初次下游存储时，观察值曾与方向 y、未来方差 future 的键重名，失败发生在任何下游训练之前。最终用独立字段重新生成。
- Git 中 pre_integer_audit 仅用于追查浮点边界修订。论文使用 statistics 下的最终表。所有合成差值和风险在 CSV 中均为比例，报告的百分点为差值乘 100。支持标志表示通过正向门槛，负向显著交互须同时看有符号区间及校正 p。
