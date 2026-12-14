# A3 · 可靠性增益归因

**已完成。** 20 组独立数据上，RAG-Net 的同工况排序准确率为 68.25%，U-Hard 为 68.26%，U-Shuffled 为 68.60%。RAG-Net 与 U-Hard 的差异区间跨零，比 U-Shuffled 低 0.36 个百分点，Holm 校正后 p 为 0.00143。Gate B、C 均未通过。

RAG-Net 高于 U-Gap 和 U-Gap-Agreement。两种间隔评分只保留约 115/168 的训练 ESS，RAG-Net 为 154.20，U-Shuffled 与之相同。U-Variance 的表现为 69.96%，领先 RAG-Net 1.71 个百分点，方向在 20/20 组一致。纯方差加权的直接归因仍需用其自身的置换对照复验。

[Phase 5 正式报告及配对区间](PHASE5_A1_A3_RESULTS.md) · [Phase 3 标签风险结果](02_RELIABILITY_VALIDATION.md)
