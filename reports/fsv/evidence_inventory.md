# FSV Phase 0 • 历史证据审计

2026-12-18。源工作树 phase6-hierarchical-attribution 在 f0c36094d54bd3ecbf382c37a59415945a378a89 干净。独立工作树 FDG-Net-fsv，分支 fsv-final-validation。v2.3.1、R1、UCOGL 诊断树存在未跟踪的探索文件，原样保留。没有独立 V2.4 冻结训练分支。相邻工作树目录按本地 FDG-Net 家族命名。

| 论文命题 | 理论与实现 | 配置和原始证据 | 判定与缺口 |
|---|---|---|---|
| 有限 R 的对角项改变平方 Energy | 距离期望展开，experiments/v2_3_2_theory_validation/energy_estimators.py | 4dfa3b3，outputs/V2.3.2/energy_v_u_comparison.csv，reports/V2.3.2/02_FINITE_R_BIAS.md | U 消除给定拟合分布下的对角偏差，历史拟合偏差仍在。无需重复推导或旧网格 |
| 共享锚点、嵌套方差和错误界 | experiments/v2_3_finite_sample_geometry/estimation.py 的逐 b EM，reports/V2.3.2_R1/02_PROPOSITION_3_MATHEMATICAL_AUDIT.md | 990ad14 的先导在 100 步上限下有 45 个 Student-t 拟合未收敛。相邻 FDG-Net-v2.3.2-r1/outputs/trusted_r1/analysis/summary.json 标记 400 面板 8000 单元完成，未跟踪。旧 V2.3.2 近间隔错误 25.04% 和插件上界 65.10% 仅归旧全局停止协议 | 代数恒等式与 iid 假设分开。新实验沿用 RAG 300 步上限，需 FSV-1 检验条件风险 |
| L/M/R 分离 | 1edc81f 的 reports/V2.4/V2.4_LMR_BRIDGE_DESIGN.md 与 V2.4_VARIABLE_SEMANTICS.md | FDG-Net 工作树仅桥接设计。V2.3 网格无 M=8，缺神经模型配对预测 | 固定 L=8，FSV-5 增加全因子与跨机制检验 |
| U 本身能否胜过 V | experiments/rag_net_phase5/design.py，configs/RAG-Net/phase5_a1_a3.yaml | outputs/RAG-Net/V1.0/phase5_a1_a3/effects.csv，20 组 U-Hard 对 V-Hard −0.231 pp，Holm p=.102 | 不支持必然优势。FSV-2 保留 V |
| 加权提升真实排序 | fdgnet/rag_net/variance_attribution.py，configs/RAG-Net/u_variance_attribution.yaml | outputs/RAG-Net/V1.1/u_variance_attribution，1301–1330，+1.454 pp，29 胜，Holm 1.86e−8 | 支持等权对照，需同信息量竞争方法 |
| 层级匹配 | fdgnet/rag_net/hierarchical_attribution.py，configs/RAG-Net/phase6_hierarchical_attribution.yaml | outputs/RAG-Net/Phase6/hierarchical_attribution，1401–1430，完整对等权 +1.432 pp，机制置换对全局 +1.380 pp，均 30 胜，Holm 1.12e−8。精确对锚点置换 +0.241 pp，20 胜，Holm .05109 | 已有置换直接复用，仍需平衡正交对照、固定项信号与独立世界 |
| 预测价值和噪声抑制 | 历史 UCOGL 检索诊断 69e83c2 与 FDG-Net/reports/research_assessment 复查 | 没有同一冻结候选的时间隔离真实预测证据 | 新增 FSV-3 与 FSV-6，独立界定证据 |

[历史重算](../../results/fsv/manifests/historical_recheck.csv) 由 experiments/fsv/history.py 核验 60 组 train、reference、embeddings 的 SHA256 后重算 13 项配对差和整数符号检验。四项指定核查均一致。未重新训练旧模型。

## Oracle 和学习器边界

experiments/rag_net_v1/build_supervision.make_panel 在面板内共享可见工况，按状态分层生成历史。目标为单条历史在生成器先验下的后验预测分布，不以其他锚点的状态配额做联合条件化。fdgnet/v2_2_1/oracle/posterior_sampling.compute_exact_posterior 只看历史。experiments/v2_3_finite_sample_geometry/oracle.build 与 reference 指定五种机制。gaussian 为逐维共享 AR 系数的高斯时间过程，gaussian_mixture 用三模式混合，二者以 64/128 阶 Laplace 求积复核。student_t 使用重尾创新，garch 以 128 粒子近似平稳初态后验并过滤末态方差，rs_var 由历史状态后验出发、未来按 Markov 转移。后三者独立双流 MC，保留未稳定近零项。粒子近似和 MC 误差均限制“真实”一词。

模拟器需要用目标后验生成有限辅助历史及独立训练尺度样本，属于数据产生假设。学习器只能看到有限样本的拟合结果和训练尺度，不能看到真实后验、状态或真实距离。普通预测只输入历史和工况。辅助历史不是同一时序的任意窗口。该假设不能直接转移到真实数据。

## 冻结与预算

复用 fdgnet/rag_net/model.py、training.py、losses.py、nested_variance.py 与 Phase 6 配置。新种子 1500 先导、1501–1530 正式，含验证偏移 40 的 930 个候选键未命中历史记录。30 组独立重复，每组 120 训练、5 验证、20 测试面板。核心 1260 次优化训练加 60 个未训练参照，201600 步。3×3 扩展复用中心格，另 1920 次训练。留一机制四方法另 1200 次。上述计划不含先导、下游。两张 RTX 4090，按种子分片。明细见 [冻结协议](protocol.md)。
