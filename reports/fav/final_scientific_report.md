# FDG-Net 最终科学报告

**中心结果。** 以未参与设计的 30 个数据种子验证，最终模型的 Oracle 三元组准确率为 76.561% [76.145%, 76.972%]。原始编码器等权 68.176%，原生加权 69.954%。配对提升分别为 8.385 和 6.607 个百分点，30/30 正向。单位是数据种子。七项主比较六项达标。

## 三项研究贡献

1. **有限监督的统计基础成立。** 继承历史与未来两层采样误差、共享锚点协方差和方向风险边界。方差不能替代错误概率。旧风险方向、逐项纠错、跨噪声稳定性和冲突缓解均没有获得支持。
2. **SIHG 的数学与基础学习价值成立，独立性能优势未成立。** 面板独立正缩放严格保留目标与梯度。相对等权，原始编码器提高 1.836 pp，统计编码器提高 2.329 pp。相对 E 的 0.142 pp 未达标，G−F 的校正单侧下界未通过。干预稳健性有证据，F 本身也做尺度归一化。
3. **统计结构支持成立。** 同 SIHG 下融合比分别去掉统计支路、换成等参数投影提高 6.549、6.598 pp。统计结构是实现几何学习的表征支持，不将其另立为第二套核心算法。交互显著但只有 0.493 pp，正向 21/30。区分条件贡献与足够大的协同效应。

## 边界与研究决策

五种预算的 I−A 增益为 7.031–8.605 pp。近平为 3.905 pp，大间隔为 11.982 pp。不稳定参考区间跨零。留一宏均 +8.191 pp，最差 +1.553 pp，留出 GMM 的绝对准确率只有 51.372%。中心 GMM 上 I 低于 H 2.460 pp，统计分支未消除所有可学习性限制。

真实下游的三套数据和两类任务没有稳定改善。Weather 冻结头相对等权的 ES 升高 0.322，Traffic 两项落后于常规监督。不能主张通用预测优势。按冻结规则为 [C 类](FINAL_RESEARCH_DECISION.md)，证据可支撑以条件分布几何学习机制为中心的论文，不能据此保证发表或声称全局最优。

## 核验入口

- [冻结协议](frozen_protocol.md) · [算法定义](formal_method.md) · [证明](theoretical_properties.md) · [旧证据](baseline_audit.md)
- [E0 审计和资源](E0_invariance_and_audit.md) · [E1 监督](E1_core_learning_report.md) · [E2 编码器](E2_encoder_report.md) · [E3 主表与消融](E3_final_ablation_report.md) · [E4 适用边界](E4_validity_boundary_report.md) · [E5 下游](E5_downstream_report.md)
- [证据矩阵](claim_evidence_matrix.md) · [方法稿](paper_method_section.md) · [实验稿](paper_experiment_section.md) · [贡献稿](paper_contributions.md) · [限制](limitations.md) · [复现](REPRODUCE.md)
