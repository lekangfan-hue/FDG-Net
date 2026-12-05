# Legacy Evidence Audit (V1 – V2.2.1) for UCOGL Final Validation

> **Audit Policy**: All legacy code, configs, raw CSV/NPZ outputs, and historical reports from V1, V2, V2.1, V2.2, and V2.2.1 are preserved **strictly read-only** (SHA-256 protected in `v1_to_v221_protection_snapshot.json`). Zero historical files are modified or deleted.

---

## 1. Executive Audit Summary

对 `fdgnet/{v2, v2_1, v2_2, v2_2_1}/`、`experiments/`、`configs/`、`reports/` 与 `outputs/` 的逐文件只读审计发现，V1–V2.2.1 已成功建立了一套受控多变量时间序列生成框架、DGCE 骨干网络、公平预算 MC 偏差分析以及初步的同工况排序实验；但在正式进入学术论文投稿前，存在 **5 项必须隔离修复的方法学与工程混杂因素**，否则无法经受严格同行评审：

| # | 审计项 | 定位文件与行号 | 发现的具体问题 | UCOGL 最终验证处理方式 |
|---|---|---|---|---|
| **A1** | **Oracle 收敛判定逻辑漏洞 (`student_t_var`)** | `fdgnet/v2_2_1/oracle/mixture_w1_reference.py:196-200`, `reports/v2_2_1/phase_a/oracle_convergence.csv:10-13` | `if lvl_ok: converged = True` 使用累积锁存器（latch）。`student_t_var` 仅在中间预算 $M_{\text{ref}}=2048$ 处达 `0.9522`（`True`），而在**最终采用的 $M_{\text{ref}}=4096$** 处跌至 `0.9138 < 0.92`（`False`），却仍被标为 `CONVERGED`。 | **修复**：收敛判定严格针对最终采用的参考预算 $M_{\text{ref}}$（且要求最后两级均达标或最终级双流严格过线），否则强制标记 `REFERENCE_UNRESOLVED`。 |
| **A2** | **Sinkhorn 与精确 $W_1$ 命名混淆风险** | `fdgnet/v2_2_1/oracle/mixture_w1_reference.py:143-195` | Phase A 实际以 `debiased_sinkhorn_reg0.05` 作为 $M_{\text{ref}}=4096$ 主参考（精确 LSA 仅算到 $M=512$），但部分表格简称其为 `Oracle Mix-W1`。Debiased Sinkhorn 为熵正则散度而非严格精确 $W_1$ 度量。 | **修复**：以显式定义、满足有限一阶矩严格度量性质的 **Trajectory-aware Energy Distance $\mathcal{E}_\Psi$** 为核心候选度量（V-statistic 精确计算），并将 Exact $W_1$、Debiased Sinkhorn、Sliced $W_1$、RBF-MMD 严格分列命名对照。 |
| **A3** | **Hidden Condition Variable（隐藏工况变量混杂）** | `configs/v2_2_1/ranking.yaml:18,21`, `fdgnet/v2_2_1/training/v221_trainer.py:111-116`, `experiments/v2_2_1/run_phase_e.py:39-41` | V2.2.1 用 `dependency_mode: joint` 生成数据（Oracle 真实分布 $P(Y \mid X, C)$ 依赖 $C$），却在主模型 `history_only` 中将 $C$ 清零，导致 Oracle 与模型观测到的工况信息不一致（存在未观测隐藏变量 $C$）；该问题同时污染了 Phase E 全局检索（尤其是 GARCH 跨工况尺度）。 | **修复**：严格分离两种任务模式：(i) **`history_only`**：Oracle 本身设为 `dependency_mode="history_only"`，确保 $P(Y \mid X, C) = P(Y \mid X)$ 零隐藏变量；(ii) **`condition_aware`**：Oracle 为 `joint` 且编码器接收可观测连续工况 $C_i$（绝不接收离散 Group ID），三元组仍严格同工况防止捷径。 |
| **A4** | **V2.2.1 `M5 vs M2` 存在五重因素混杂（含 10× MC 预算不公平）** | `fdgnet/v2_2_1/training/v221_trainer.py:480`, `within_condition_ranking.py:19-60`, `selective_ranking.py:38-74` | V2.2.1 中 `M2_within_hard` 使用 **Hinge + `min_gap=0.05` + 单次 `r=0` ($M=64$)**，而 `M5_selective_within` 使用 **Softplus + 无 `min_gap` + 全部 $R=10$ 重复 ($B=640$，10 倍预算!) + 连续加权 `|2q-1|` + 硬阈值筛选 $\tau$**。因此 `M5 vs M2` 增益不能归因于单一“不确定性筛选”。 | **修复**：设计严格等总预算 $B = R M = 640$ 的 **8 方法正交对照（`M1, M2, A1..A5, UCOGL`）**，其中无重复方法使用 **Pooled $1 \times 640$**，确保 UCOGL 相比对照**零 MC 预算优势**，每组消融仅变动单一算法部件。 |
| **A5** | **单数据生成 Seed 与动态 Patch 混杂** | `experiments/v2_2_1/run_phase_c.py:169`, `v221_trainer.py:430-431` | V2.2.1 10-Seed 确认实验全部共享单个数据生成种子 `seed=42`，无法检验跨数据集泛化；且 `v221_trainer.py` 对短 $H$ 自动切换 `patch_size`。 | **修复**：采用 **5 独立数据生成 Seed × 5 独立模型训练 Seed**（与 Pilot 调参 Seed 完全隔离）并执行以数据生成 Seed 为聚类单位的分层统计检验；所有实验和全部 $H$ 严格冻结相同 Tokenization（`patch_size=4, patch_stride=2`）。 |

---

## 2. 历史成果分类清点

### 2.1 可以直接保留并复用的基础资产（经只读核验有效）

1. **可控多变量统计生成机制（`fdgnet/v2/data/history_conditioned_oracles.py` & `fdgnet/v2_2/oracle/extended_mechanisms.py`）**：
   - `gaussian_var`（时间依赖差异）、`gaussian_coupling`（跨变量耦合差异）、`student_t_var`（重尾差异）、`mixture_var`（多峰差异）、`garch`（条件异方差波动聚集）、`regime_switching_var`（机制切换）；全部提供解析贝叶斯隐状态后验 $P(S=s \mid X_i)$，无模型估计冒充 Oracle。
2. **DGCE 编码器骨干（`fdgnet/models/dgce.py`）**：
   - 保持网络结构不变（不增加额外注意力层或复杂模块），保证性能变化完全来自 UCOGL 监督机制。
3. **V2.2.1 Phase B 公平预算 $B=640$ 负向机理发现（`reports/v2_2_1/phase_b/mc_budget_comparison.csv`）**：
   - 证实了在等总预算下，简单将 OT 预算拆分为 $R$ 份求距离平均（Ensemble）会因小样本正偏置膨胀而系统劣于单次池化（Pooled）；该发现直接奠定了 UCOGL **分离“任务 A：Pooled 点值估计”与“任务 B：独立重复排序可靠性估计”**的设计动机。
4. **V2.2.1 Phase A 三几何对照结论**：
   - 证实 Posterior Euclidean / Hellinger 与真实未来混合轨迹分布距离存在根本差异，彻底否决了 V2.2 的 Posterior MDS 代理。

### 2.2 需要重新计算或严格重构的指标与实验

1. **Oracle 参考收敛（E1）**：在 Trajectory-aware Energy Distance $\mathcal{E}_\Psi$ 与 4 类对照度量下重新验证 6 类机制的**最终预算 $M_{\text{ref}}$ 双流收敛性**（特别复核 `student_t_var` 在 Energy Distance 下的收敛表现）。
2. **等预算 $B = RM$ 距离可靠性与重复一致性（E2）**：同时度量 Pooled vs Ensemble 的 Bias、Variance、Spearman、Kendall、Pairwise Accuracy、Ranking Error Rate 与 Repeat Consistency。
3. **8 方法正交公平对照与分层确认实验（E3）**：在严格等总预算 $B = 640$、严格对齐 `history_only` 与 `condition_aware` 任务设定下，采用 5 独立数据 Seed × 5 独立训练 Seed 重新评估。
4. **有限样本泛化（E4）**：解耦 $N = G \times A$（分别改变 $G$ 和 $A$）、固定 Tokenization 改变 $H$、以及固定总预算 $B$ vs 固定单批 $M$ 改变 $R$。
5. **无隐藏工况混杂的非泄漏分布检索与概率预测（E5）**：在匹配工况观测设定下重新评测 Top-K Local Energy Distance、Local $W_1$、Retrieval Regret、Energy Score、Variogram Score、Marginal CRPS 与 Marginal Coverage。

### 2.3 不应再用于论文主结论的历史结果

- **V2.2 Posterior MDS Reference**（`reports/v2_2/phase_2/` 中称为 "Oracle Upper Bound" 的数值）：禁止作为 Oracle $W_1$ 或理论上界引用。
- **V2.2 Phase 3B 混合 OT 后端的 $N$-sweep**（在 $N=1024$ 处切换后端）：已被 V2.2.1 废止，不得用于论文主图。
- **V2.2.1 `moment_matched_bimodal`**：已证实为 `REFERENCE_UNRESOLVED`，禁止纳入确认性主结论。
- **V2.2.1 `student_t_var` 的 `CONVERGED` 状态标注**：因系中间级锁存误判，须以 E1 重新严格检验结果为准。
- **V2.2.1 `M5 vs M2` 10-Seed 显著性数字**：因存在 10× MC 预算差与 Hinge/Softplus 混杂，不得直接作为“不确定性筛选独立贡献”的论文主结论，必须由 UCOGL E3 的严格等预算正交消融取代。

### 2.4 最终验证执行清单

| 项目 | 核查发现 | 处理与证据 |
|---|---|---|
| 原始资产 | V1 至 V2.2.1 的代码、配置、历史报告和已有结果保留。保护快照覆盖 165 个文件。 | 运行全量回归、逐项 SHA-256 校验和 Git 历史路径差异检查。 |
| M5 的贡献识别 | M2 用单次 64 样本的点估计、硬标签、Hinge 和固定距离间隔。M5 用多批样本、重复排序的软标签、Softplus 型目标、连续加权和筛选。两者都不能解释为使用 640 个样本计算一次池化点距离。 | 新 E3 使用同预算的 Pooled、Ensemble、同源硬/软标签、直接权重、下界权重及选择性对照。 |
| 新验证的旧随机流 | UCOGL 首轮的算术偏移在数据种子间存在交叉，例如相差 3 的种子，前者的验证 MC 首批首锚点与后者的训练描述符首锚点可取同一 RNG seed。 | 保留首轮结果，分区复跑使用按机制、模式、数据种子和角色命名的种子根。旧结果中的跨数据种子独立结论降为探索。 |
| A 扫描的评估单位 | 首轮在调训练 A 时也更改了验证和测试组的锚点数，A 曲线混入评估面板差异。 | 复跑 A 使用固定 12 锚点的验证和测试组，同一个数据种子内共用最终评分几何。 |
| 下游评分与基线 | 原 E5 入口引用了仓库里不存在的评分模块，将独立 MSE 编码器标作原版 DGCE。 | 复用仓库的概率评分，恢复原 DGCE/FDAR 目标，对训练库执行检索并分别记录边际与轨迹矩形覆盖。 |
| 理论和统计解释 | 重复一致性、真实排序正确率、均值间隔错误率及概率预测能力对应不同统计对象。 | E2 使用独立校准与评价流，E3 对数据种子配对，E5 在独立观察未来上评分。 |

此清单记录审计决定。各实验是否运行到目标样本规模、统计结果与尚未通过的验收项以对应 Manifest 和最终实验报告为准。
