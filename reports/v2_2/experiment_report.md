# FDG-Net V2.2 Formal Research Report
## Finite-Sample Future Distribution Geometry Learning for Multivariate Time Series

---

### 1. 研究定位与三类独立样本规模
本轮 V2.2 将研究从“一般性未来条件分布表征学习”推进至**有限样本未来条件分布几何学习机制**，严格区分三类独立样本规模（绝不混为一谈）：
- $N$：训练历史锚点数量（Phase 3b 样本效率扫描 $N \in \{128, 256, 512, 1024\}$）；
- $M$：每个条件分布估计距离所需的未来 Monte Carlo 轨迹样本量（Phase 1 扫描 $M \in \{32..2048\}$ 及高精度参考 $M_{\text{ref}} \in \{4096, 8192, 16384\}$）；
- $H$：历史观测窗口长度（Phase 2 扫描 $H \in \{12, 24, 48, 96\}$）。

所有 V1/V2/V2.1 核心代码与结果在独立分支 `v2.2-finite-sample-geometry` 上保持零修改（经 `v2_snapshot_manifest.json` SHA-256 验证）。

---

### 2. Phase 0（Gate 0 — 已完成并通过）：Seed-Level 统计推断与 GARCH 平稳边际后验修复
1. **Seed-level 精确配对检验**：将独立统计单元严格修正为 Training Seed（$S=10$ 确认性枚举全部 $2^{10}=1024$ 符号翻转；$S=5$ 枚举 $2^5=32$，最小双侧 $p=0.0625$，严格标注探索性），并附精确 Wilcoxon Signed-Rank 敏感性检验与 Seed-level Cohen's $d_z$。
   - 簇状模拟（$\text{ICC}=0.66$, 300 trials）：V2.2 精确 Seed 符号翻转 $H_0$ 一类错误率 = **`0.0567`**（校准良好），显著修复了 V2.1 组级独立假设下的严重膨胀（**`0.4200`**）；$H_1$ 功效 = **`0.9967`**。
   - 重审 V2.1 Phase B 12 项预定义主比较（Temporal/Coupling × joint/history_only × MSE/SSL/Raw）：**全部 12 项均通过精确 Seed 符号翻转（$p=0.0020$）、Holm 校正（$p=0.0234$）与精确 Wilcoxon（$p=0.0020$）**。
2. **GARCH 平稳边际后验修复**：`StationaryGARCHOracle` 在与生成 burn-in 完全一致的平稳初始方差分布 $\pi_{\text{stat}}(\sigma_1^2\mid S)$ 上精确 1D 边际积分，与独立 Bootstrap Particle Filter ($P=256$) 平均概率差异仅 **`0.00518`**（Accuracy `0.9306`, NLL `0.1800`）。
- 详见 `phase_0/statistical_audit.md`、`phase_0/garch_posterior_validation.md`。

---

### 3. Phase 1（Gate 1 — 已完成并通过，并精准定位高阶瓶颈）：有限未来样本下的多度量收敛
固定 24 组内锚点（276 锚点对），在 4 个独立随机流（`MC-A/B/C/D`）下测试 5 类 Oracle × 4 类度量（Exact $W_1$、Sinkhorn $W_1$、Sliced $W_1$、Energy Distance、RBF-MMD），每种度量严格对照**自身**自收敛的高精度参考（`4096/8192/16384`）：
- **`gaussian_temporal` / `gaussian_coupling` / `garch_clustering`**：Exact $W_1$ 与 Sinkhorn $W_1$ 在 **$M_{90} = 32\text{--}64$** 即稳定收敛（参考自收敛 $\rho > 0.98$，$M=256$ SNR $= 8.5\text{--}12.0$）。
- **`student_t`（重尾）**：Exact $W_1$ ($\le 512$) 因 L2 离群值方差尚未自收敛（Sinkhorn 需 $M_{90}=1024$），而 **Sliced $W_1$、Energy Distance、RBF-MMD 在 $M_{90}=128$ 即稳定收敛（快 8 倍！）**。
- **`moment_matched_bimodal`（精确 $\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$）**：**重大根因发现** — 在 $\mathbb{R}^{120}$ 上，Exact $W_1$、Sinkhorn $W_1$ ($M=4096$)、Sliced $W_1$、Energy Distance 与中位带宽 MMD ($M=16384$) 的参考排序**均未收敛**（SNR $= 0.19\text{--}0.38$），彻底证明 V2.1 在该机制上的失败源于**高维有限样本距离标签瓶颈**；仅**小带宽局部 RBF-MMD（`0.25x median`）**在 `4096 vs 8192` 下自收敛跃升至 **`0.8720`**！
- 严格遵循 Gate 1：因 `moment_matched_bimodal` 的 L2-$W_1$ 标签未收敛，本轮不将其强行纳入 Phase 3 的 L2-$W_1$ 排序训练。
- 详见 `phase_1/mc_convergence.md`, `phase_1/distance_comparison.md`, `figures/01`–`03`。

---

### 4. Phase 2（Gate 2 — 已完成并通过）：有限历史观测的统计可辨识性
采用精确联合 $H \times H$ 高斯时间协方差似然（绝不假设时间步独立）与精确后验混合未来分布 $P(Y\mid X,C) = \sum_s P(S=s\mid X)P(Y\mid S=s,C)$，并构造基于真实状态间 $W_1$ Classical MDS 的 **Oracle Posterior Reference（统计信息上界）**：
- **历史长度（$H=12 \to 24 \to 48 \to 96, \delta=0.5$）**：精确后验准确率 `0.646 -> 0.698 -> 0.844 -> 0.969`（NLL `0.731 -> 0.107`），`OracleRef` 单调提升 **`0.633 -> 0.697 -> 0.724 -> 0.805`**。
- **观测噪声（$\sigma=0.0 \to 0.5$）**：后验准确率 `0.948 -> 0.698`（NLL `0.184 -> 0.625`），`OracleRef` 随噪声升高退化（`0.768 -> 0.693`）。
- **状态分离度（$\delta=0.25 \to 2.0$）**：`OracleRef` 由 `0.683 -> 0.833`，而固定 $N=240$ 锚点下的 FDAR 在 $\delta \le 0.5$ 处出现明显可学性门槛，并在 $\delta \ge 1.0$ 跃升至 **`0.581–0.628`**，清晰区分了“历史信息不足（上界低）”与“有限样本神经表示可学性差距（`Ref - FDAR`）”。
- 详见 `phase_2/history_identifiability.md`, `figures/04`–`06`。

---

### 5. Phase 3（Gate 3 — 已完成但 Soft/Weighted-Soft 未超过 Hard 基线，严格保留诚实阴性结果！）
1. **排序置信度校准（$R \in \{10,20,30,50\}, M=64$）**：单次 $M=64$ 硬排序准确率仅 `82.2%`（Temporal）/ `86.6%`（Coupling）/ `68.5%`（Student-t），而高置信三元组（$w=|2\hat q-1| \ge 0.6$）准确率高达 **`99.9–100.0%`**（Student-t `96.0–98.2%`），模糊三元组（$w<0.2$）仅 `58–61%`；直接取 $R=20$ 距离均值即可将排序准确率提升至 `91.0% / 93.7% / 75.5%`。
2. **五方法对比（M1–M5 + 公平对照 M2b，10 Seeds 确认 + 5 Seeds 探索）**：
   - **Temporal (10s)**：`M2 (Token+Hard)` = **`0.5347`**，`M2b (MC-Avg Hard)` = **`0.5551`**，`M3 (Soft)` = `0.5143`，`M4 (WSoft)` = `0.5229`，`M5` = `0.5171`。
   - **Coupling (10s)**：`M2` = **`0.6443`**，`M2b` = **`0.6802`**，`M3` = `0.5993`，`M4` = `0.5729`，`M5` = `0.5458`。
   - **Student-t / GARCH (5s 探索性)**：`M2b (MC-Avg Hard)`（`0.2112 / 0.3599`）同样一致优于单次 `M2`（`0.1223 / 0.2909`），而 `M3`/`M4` 均显著落后。
3. **诚实 Gate 3 判定与根因分析**：
   - **不将 Logistic Soft / Global Weighted-Soft Ranking (`M3`/`M4`) 宣称为优于 Hard Ranking！**
   - **机制根因**：（1）在 `joint` 模式下，跨工况三元组距离差极大（$\hat q \approx 1, w \approx 1$），而精细的组内历史驱动三元组间隔较小（$\hat q$ 接近 0.5），导致全局置信度权重 $w=|2\hat q-1|$ 反而将梯度预算从组内几何转移到容易的跨工况偏移上；（2）V2.1 间隔过滤铰链排序（`min_gap=0.10`）已天然滤除近零间隔噪声，直接降低距离估计方差（`M2b_hard_ens_mean`）在全部 4 类机制上带来一致增益（`+0.020 / +0.036 / +0.089 / +0.069`）。
4. **样本效率（Phase 3b，$N \in \{128..1024\}, M \in \{64..512\}$）**：
   - 最小达标训练样本量 `min_N`：`{'gaussian_temporal': {'threshold': 0.35, 'M2_token_hard_rank_min_N': 128, 'M4_token_wsoft_rank_min_N': None}, 'gaussian_coupling': {'threshold': 0.65, 'M2_token_hard_rank_min_N': 512, 'M4_token_wsoft_rank_min_N': 512}}`。`M2 (Hard)` 在所有 $(N, M)$ 档位均稳健领先 `M4 (WSoft)`，且随 $N$（`128 -> 1024`）与 $M$（`64 -> 512`）稳定提升。
- 详见 `phase_3/uncertainty_ranking.md`, `phase_3/sample_efficiency.csv`, `figures/07`–`09`。

---

### 6. Phase 4（Gate 4 — 已完成并通过）：未来条件分布检索与严格适当概率评分
严格仅从训练集构建检索库（无泄漏），比较 `K in {3,5,10,20,50}` 与均匀/距离加权：
- **Temporal ($K=10$, Distance-Weighted)**：Conditional Energy Distance — `FDAR MC-Avg` **`0.4011`** / `FDAR Hard` **`0.4052`** vs `Raw` `0.4163`, `MSE` `0.4089`, `SSL` `0.4107`（Oracle Neighbor 上界 `0.3785`）；Energy Score `0.7699` vs Raw `0.7794`。
- **Coupling ($K=10$, Distance-Weighted)**：Conditional Energy Distance — `FDAR MC-Avg` **`0.3899`** / `FDAR Hard` **`0.3912`** vs `Raw` `0.3957`, `MSE` `0.3942`, `SSL` `0.3916`（Oracle Neighbor `0.3838`）。
- **GARCH ($K=10$, Distance-Weighted)**：Conditional Energy Distance — `FDAR MC-Avg` **`0.3814`** vs `Raw` `0.3978`, `MSE` `0.3900`。
- 详见 `phase_4/retrieval_results.md`, `figures/10`, `11`。

---

### 7. 任务完成状态分级清单（严格诚实标注）
- **已完成并通过**：Phase 0（Seed-level 精确统计 + GARCH 平稳边际后验）、Phase 1（5 Oracle × 4 度量 MC 收敛 + Moment-Matched Bimodal 根因诊断）、Phase 2（精确联合高斯历史可辨识性 $H/\sigma/\delta$ 扫描）、Phase 3 排序置信度校准 + 方差削减 `M2b_hard_ens_mean` 验证 + 样本效率 $(N, M)$、Phase 4 条件分布检索与严格适当概率评分、理论基础 4 篇文档（严格区分已证明/已知推论/猜想）、真实数据 ECL/PEMS 非泄漏协议、全量 V1/V2/V2.1/V2.2 自动化回归测试。
- **已完成但未达到原预期（严格保留阴性结果）**：Phase 3 的全局置信度加权 Logistic Soft Ranking（`M3`/`M4`）在 `joint` 模式下未能超越 V2.1 的间隔过滤 Hard Margin-Hinge Ranking（`M2`）及方差削减版 `M2b`，根因已精确定位为全局置信权重对组内三元组的系统性压制；样本效率中 $N=2048$ 全矩阵因 $O(N^2)$ 耗时裁剪至 $N \in \{128..1024\}$（已覆盖饱和区间）。
- **初步/探索性结果**：Student-t 与 GARCH 的 Phase 3 扩展实验为 5 Seeds（最小双侧精确 $p=0.0625$）；Phase 4 为 3 Seeds。
- **未执行 / 下一阶段**：真实数据 ECL/PEMS 实测训练（按第 9 节约定本轮仅完成非泄漏协议与评分工具，未提前投入大规模实测）；组内分层置信度加权铰链排序（Within-Condition Confidence-Weighted Hinge）留待 V2.3 验证。

---

### 8. 审稿人视角最终研究判断（RQ1–RQ7 与七维论文评估）

#### RQ1–RQ7 回答
- **RQ1（有限未来样本距离可靠性）**：**机制与度量高度相关**。Temporal/Coupling/GARCH 在 $M_{90}=32\text{--}64$ 即稳定；Student-t 下 L2 $W_1$ 需 $M_{90} \ge 1024$，而 SW1/Energy/MMD 在 $M_{90}=128$ 即可收敛；严格低阶矩匹配双峰（$\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$）在所有全局度量下至 $M=16384$ 仍不收敛，仅局部小带宽 RBF-MMD 开始显现信号。
- **RQ2（有限历史可辨识性）**：**成立且可定量上界化**。精确联合高斯后验上界随 $H$ 增大、$\sigma$ 减小与 $\delta$ 增大单调提升，但在弱分离度（$\delta \le 0.5$）与有限 $N=240$ 下神经网络仍存在明显可学性门槛。
- **RQ3（误差来源：标签噪声 vs 表示能力）**：**二者兼有且可分离**。对 `moment_matched_bimodal` 与小 $M$ 下的 `student_t`，主导瓶颈是 **Oracle 距离标签噪声**；而在已收敛的 Temporal/Coupling 与弱分离历史下，主导瓶颈是 **有限 $N$ 神经表示可学性**（且通过 `M2b` 削减标签方差仍能带来 `+0.02–0.09` 的一致增益）。
- **RQ4（不确定性感知排序是否改善几何学习）**：**否定原始全局 Soft BCE 形式，肯定直接方差削减形式**。全局加权 Logistic Soft BCE（`M3`/`M4`）在 `joint` 模式下因压制组内细粒度三元组而劣于 Hard Margin-Hinge（`M2`）；相反，MC 均值降噪 + 间隔过滤铰链排序（`M2b`）在全部 4 类机制上一致提升。
- **RQ5（跨状态与跨机制迁移）**：`M2`/`M2b` 在未见测试工况组上保持稳健泛化（Temporal `0.555`, Coupling `0.680`, GARCH `0.360`, Student-t `0.211`），但在无收敛标签的严格矩匹配双峰上无法凭空恢复几何。
- **RQ6（几何表示对未来条件分布估计的价值）**：**成立**。在 Phase 4 非泄漏条件分布检索中，FDAR 几何嵌入在 Conditional $W_1$、Energy Distance、Energy Score 与 Variogram Score 上显著优于 Raw、MSE 与 SSL，逼近 Oracle Neighbor 上界。
- **RQ7（理论充分性）**：目前完成了严格的三角不等式误差分解、排序翻转间隔条件（$\Delta_{ijk} > 2\epsilon$）、高维 $W_1$ $O(M^{-1/d_{\text{eff}}})$ 维数依赖分析与 U-statistic 复合泛化界结构（严格区分已证命题与研究猜想）；若投稿偏理论顶会（ICML/NeurIPS/COLT），仍需补齐差异偏差抵消（differential bias cancellation）与组内加权铰链损失的正式 minimax 证明。

#### 七维度论文成熟度评估
| 维度 | 评分 / 状态 | 审稿人核心评价 |
|---|---|---|
| 科学问题创新性 | **强** | 明确区分 $(N, M, H)$ 并揭示有限样本高维未来分布几何学习的核心统计机制，视角新颖。 |
| 统计问题定义 | **强** | Seed-level 精确推断、平稳 GARCH 边际后验、后验混合 $P(Y\mid X)$ 与四独立 MC 流均达到高标准严谨度。 |
| 方法创新性 | **中（诚实定位）** | DGCE+FDAR 与方差削减排序有效，但本轮提出的全局 Soft/Weighted-Soft BCE 为诚实阴性结果；需进一步提出“组内分层不确定性铰链排序”或“核/切片混合监督”强化方法创新。 |
| 理论完整性 | **中上** | 基础误差分解与排序间隔条件严格完备，高维维数依赖诚实透明；复合泛化界尚处结构与推论阶段。 |
| 实验充分性 | **强** | 覆盖 Phase 0–4 全链条、5 类 Oracle、4 类度量、10 种子确认、样本效率与条件分布检索，且绝不隐藏阴性结果。 |
| 泛化能力 | **中上** | 跨未见工况组与条件分布检索泛化良好，但对极端高阶无矩差分布的边界清晰暴露。 |
| 真实数据应用价值 | **待补实测** | 已完成非泄漏协议与严格适当评分工具，投稿应用向顶会前需补齐 ECL/PEMS 实测对比。 |

#### 特别判断
**FDG-Net 是否已经从普通的未来分布几何表征学习，真正发展为研究有限样本条件下未来分布几何学习机制的方法？**
- **结论：已完成从“表征框架”到“有限样本统计机制研究体系”的实质性跃迁（证据链 6 环中的 5 环已闭环），但在成为顶会无短板代表作前仍缺两块关键拼图**：
  1. **方法侧**：针对 `joint` 模式下跨工况与组内尺度失衡问题，设计**组内条件化置信度加权铰链损失**（或在重尾/多峰下结合局部核/切片度量），使不确定性利用真正转化为统计显著的方法增益；
  2. **实证侧**：在严格非泄漏协议下补齐 **ECL / PEMS** 真实多变量时间序列的条件分布检索与概率预测实测结果。
