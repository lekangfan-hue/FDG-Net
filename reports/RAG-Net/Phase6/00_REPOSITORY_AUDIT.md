# Phase 6.1 代码与研究设计审计

基线为 rag-net-v1.1-u-variance-attribution 的 f804f3f9f1e81865c06bc237a6043545f848ed02。检查 status、branch -a、最近十次提交和该提交的文件变更后，从干净基线独立建立 phase6-hierarchical-attribution 工作树。V1.1 配置、报告、统计表及相邻工作树 30 份 train.npz 存在。旧数据只用于权重结构诊断。

## 监督链条

- [Phase 5 数据生成](../../../experiments/rag_net_phase5/design.py) 的 training_supervision 只接收训练面板。每个面板有 8 个历史锚点，共用一个可见工况。M=32 为辅助历史条数。轨迹尺度由训练面板的 normalization 流确定，网络输入的均值和标准差来自训练历史和工况。每个历史重复单独拟合 EM。
- [估计量](../../../fdgnet/rag_net/estimators.py) 保持轨迹变换与平方 Energy 估计。pair_to_triplets 将 28 个无序对索引成每锚点 21 个候选对，margins 取右减左。U 间隔保留符号和负估计，无开方。
- [嵌套方差](../../../fdgnet/rag_net/nested_variance.py) 沿未来重复求均值，再跨历史重复求样本方差并除以 B。[V1.1 定义](../../../fdgnet/rag_net/variance_attribution.py) 核对历史分量除以 B 加未来分量除以 BC 的恒等式。历史分量可以为负。主权重只依赖非负的完整均值方差，尺度取本重复全部训练三元组的中位数。所有方法共享完整均值符号，零方向权重为零。
- [置换](../../../fdgnet/rag_net/reliability.py) 的 shuffle_pairs 按锚点在有效项中抽取排列。H2 复用该函数，在每个分组独立派生随机流。原实现的面板级随机根随锚点循环推进，本轮增加显式组键，允许自然固定点。

## 训练与评估

- [训练](../../../fdgnet/rag_net/training.py) 的 fit 用同一模型种子初始化 PyTorch 和 NumPy 排程。每轮重排 120 个完整面板，12 个面板一批，16 轮共 160 次 AdamW 更新。以模型初值、排程哈希和末态检查配对。
- [损失](../../../fdgnet/rag_net/losses.py) 的 ranking_loss 对标签和权重 detach，平票置零，按整批计算 sum(w × softplus(−yg/0.15)) / max(sum(w), 1e−12)。零质量跳步，全组必须零跳步。分母没有按面板单独归一化。H2/H3 保持批次权重集合，H4/H5 可同时改变分母、ESS 和监督份额，因此后两种相邻差有替代解释。
- [独立评价](../../../experiments/rag_net_v1/evaluate.py) 在所有末轮模型确定后生成两流 Oracle，沿用 4096/8192 参考检查、稳定掩码及分桶。主指标用完整 168 项，任一侧平票按半分。测试参考不参与训练和选择。
- [V1.1 统计](../../../experiments/rag_net_variance_attribution/analyze.py) 依次平均同面板两模型、机制内四面板和五机制，以数据种子为独立单位。沿用半分整数格点及双侧精确符号翻转、Holm 联合校正、独立整数频数复核。改为六项预设比较及新的自举种子，保留 24/30 严格正向门槛。

## 结论边界

V1.1 锚点内打乱后仍保留 83.86% 平均增益。此次逐级放宽置换范围。平方和分解刻画权重本身，相邻性能差给出总差的算术展开，两者均不足以单独确定因果机制。Batch 1 固定一个 M/R 预算。
