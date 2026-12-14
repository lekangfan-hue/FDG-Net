# RAG-Net Phase 5 的 A1 与 A3

正式数据使用 20 组独立的数据种子 1201–1220。每组从五种已有机制分别抽取 24 个训练面板和 4 个独立测试面板，共 120 个训练面板与 20 个测试面板。维度固定为 4，每个面板含 8 个共享工况的历史锚点。面板种子为数据种子乘 100 加预先指定的偏移，训练使用 0–23，测试使用 60–63。种子 1200 只用于完整流程先导，分析不读取先导结果。

训练保持单个 M/R 预算 \(M=32,R=32,B=24,C=5\)。每组数据用同一组辅助历史、EM 拟合和未来云构造 V 与 U 平方距离。系数、输入标准化和轨迹映射的尺度由各组训练面板计算。五种机制合训，机制身份只用于生成数据与分层评价。模型结构、温度、学习率和 AdamW 继承 Phase 4。所有方法各训练 16 轮，每批 12 个面板，固定末轮模型。每组用两个模型种子，初始化和训练顺序在方法间配对。

- **A1** 用 V-Hard、U-Hard、V-RAG、RAG-Net 分离估计量与赋权。比较 U-Hard 对 V-Hard、RAG-Net 对 U-Hard、V-RAG 对 V-Hard、RAG-Net 对 V-RAG。平方 U 的条件无偏性针对拟合分布，网络收益要用独立测试直接判断。
- **A3** 预设 RAG-Net 对 U-Hard、U-Gap、U-Cantelli、U-Agreement 与 U-Shuffled。U-Shuffled 在同一面板与锚点下整体打乱两项权重，保留标签与全体 ESS。U-Hard-Split、U-Variance 与 U-Gap-Agreement 用于诊断双向标签、纯方差和控制方向一致性的纯间隔。两个实验重复的 RAG-Net 对 U-Hard 只训练一次，每项主指标配对差只计一次。

训练结束后才生成公共测试参考。参考沿用 Phase 4 的 64/128 阶积分及两路 4096/8192 样本检查。所有测试面板进入主指标，另报告参考通过面板的敏感性分析、稳定三元组和冻结的四个间隔分桶。权重、置换和训练尺度不读取参考方向或间隔。

主指标是同工况排序准确率。先在同一测试面板上平均两个模型，再等权平均同一数据种子下的面板和机制。独立推断单位是完整数据种子。沿用 2,000 次种子级 bootstrap、双侧精确符号翻转和 95% 区间。8 个不重复主比较共同做 Holm 校正。次要比较按指标单独标记为探索性。正向主要证据要求配对区间下界大于零且校正 p 小于 0.05。B 的主指标比较 RAG-Net 与 U-Hard。C 同时需要超越 U-Gap、U-Cantelli、U-Agreement 和 U-Shuffled，并结合稳定近间隔与大间隔表现。A2 的方差分量训练与 A4 的跨预算、跨机制泛化留待此前证据明确后评估。

正式配置和运行代码在收集正式结果之前已提交到本地 Git。参考失败不会触发更换种子或选择性重训。

[冻结配置](../../../configs/RAG-Net/phase5_a1_a3.yaml) · [运行代码](../../../experiments/rag_net_phase5/run.py) · [分析代码](../../../experiments/rag_net_phase5/analyze.py)

## 复现

在研究工作树根目录执行。需要可读的 Phase 4 Gate A 归档和 RTX 4090。原运行把 20 个种子按序分给四个进程，两张卡各运行两个进程。单卡可顺序执行同一设计。完整复跑可使用独立工作树保存新结果。运行回执标注每组的内容哈希，重复执行同一组时校验已完成结果。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
rag_python=../FDG-Net/.venv/bin/python
"$rag_python" -Bu -m experiments.rag_net_phase5.run --pilot
"$rag_python" -Bu -m experiments.rag_net_phase5.run
"$rag_python" -Bu -m experiments.rag_net_phase5.analyze
"$rag_python" -Bu -m experiments.rag_net_phase5.figures
```

监督数组、参考、嵌入、检查点和逐组训练日志保存在本地。可用每组 `run.json` 校验。分析脚本从嵌入及测试参考重算逐面板指标，核对训练预算一致以及各组随机根互异。
