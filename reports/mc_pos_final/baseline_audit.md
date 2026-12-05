# MC-POS 基线审计与冻结决定

基线为 paper-mc-pos 分支的父提交 `54418a92be7acdaf9d392f7731b0d00cc8cbce38`。分支创建前工作区干净，本地与 origin 的 ucogl-final-validation 引用一致。V1、V2、V2.1、V2.2、V2.2.1 及 UCOGL 文件作为只读证据。

| 模块 | 审计发现与处理 |
|---|---|
| Oracle | 复用 UCOGL 的 Oracle 工厂、工况匹配规则和后验未来采样。主实验使用 condition-aware，编码器可见连续工况。工况 ID 用于训练三元组和评测分层。 |
| 轨迹度量 | 复用平方根 V-statistic Trajectory-aware Energy Distance，E1 冻结差分权重 (1, 0.5, 0.25)。数值容差内的负平方距离由现有实现归零，超容差会报错。训练尺度独立于测试。 |
| E2 耦合 | 独立复核先为每个重复生成每锚点轨迹和成对距离表，再从同一表做间隔差。两个距离共享同一锚点云。MC-POS 保留此方案，独立命名训练、验证、概率参考与高预算几何参考随机流。 |
| 池化和重复 | 比较预算为每条件分布 B=RM。一次性使用同一批 B 轨迹计算距离，和平均 R 个距离或 R 个符号是三个不同的操作。主 Hard-BCE 使用前者，单个 M 样本重复的质量另计。 |
| 网络和基线 | 复用同一个 DGCE 编码器、TokenDescriptorLoss、原 FDARLoss 与 M1/M2 Hinge 入口；封装 MC-POS、同源多数方向、固定平滑和间隔软标签。保留 Hoeffding 权重版作为 UCOGL 对照。 |
| E1 和测试参考 | E1 的两组 mixture_var 未过最终双流门槛。Gaussian VAR、Gaussian Coupling、Student-t VAR 和 GARCH 进入新实验，仍对每个新面板执行独立双流 4096 样本门槛。 |
| 统计 | UCOGL 最终报告的确认区间按数据种子聚类。旧版算术随机偏移的跨流重叠已记录，五簇下双侧精确符号翻转的最小 p 为 0.0625。新实验不合并旧簇。 |

## 历史结果

E3 通过高预算复评分的宏平均 Within-Condition Spearman。

| 方法 | Spearman |
|---|---:|
| M1 Global | 0.46841 |
| M2 Within | 0.45891 |
| Hard-BCE pooled | 0.48339 |
| Hard-BCE repeat majority | 0.48045 |
| Soft-BCE | 0.49745 |
| Weighted-Hard | 0.48956 |
| Weighted-Soft empirical | 0.48543 |
| Selective | 0.48113 |
| UCOGL | 0.48694 |

固定 35 轮旧复验的 UCOGL 减 Soft-BCE 为 −0.0360，Holm 配对 t 检验 p=0.0813，Holm 精确符号翻转 p=0.25。已有 Soft-BCE 相对等源硬标签的方向性线索仍需新数据种子及固定平滑对照。

历史 E5 包含 UCOGL、M1、M2、Raw History、DGCE/FDAR 与研究用 Oracle 邻居。**历史 E5 未训练 Soft-BCE**，因此不能用它直接断言 Soft-BCE 的检索效应。UCOGL 在 condition-aware / history-only 的 K=10 遗憾为 0.02869 / 0.02158，FDAR 为 0.01879 / 0.00820。邻居由嵌入欧氏距离选取，遗憾以经验轨迹 Energy Distance 最佳 K 邻居作参照。另报经验局部 W1、独立未来观测 Energy Score、Variogram Score、边际 CRPS 和坐标覆盖率。新诊断先复用历史嵌入，再用确认性 MC-POS 模型做小规模下游评估。

E4 已有 G、A、H、M、R 和固定预算扫描。共享的样本预算和不同的监督统计对象应分别解释。E5 的几何距离、局部邻域、检索候选集和概率评分不等价。各机制内重新训练的稳定性不能替代在未见机制上的迁移检验。

历史证据入口位于 [报告与复现](../ucogl_final_validation/final_experiment_report.md)、[历史资产审计](../ucogl_final_validation/legacy_evidence_audit.md) 和 [历史消融](../ucogl_final_validation/ablation_report.md)。

## 冻结决定

MC-POS 使用半票 tie 的独立重复排序频率，无权重 BCE，欧氏嵌入距离。旧基线的 Hinge 维度缩放按原实现，所有 BCE 臂的 logits 对同一嵌入、同一温度使用相同尺度。每个模型使用固定轮数和验证集检查点。独立 pilot 用验证指标定温度和平滑参数，Phase 2 的固定 B 分配也只使用验证表现。固定 B 的备用配置为 R=16、M=40。四种机制按数据种子严格配对，主要指标只有 Within-Condition Spearman。

经验概率目标使用与训练和有限预算评价完全独立的同 M 重复参考。总体方向另用高预算双流距离，保留两者因估计偏差而不一致的可能。
