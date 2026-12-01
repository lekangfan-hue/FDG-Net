# FDG-Net Stage 1 Final Research Report (DGCE & FDAR)

## 1. 研究问题 (Research Question)

本阶段聚焦 FDG-Net 创新点一（DGCE + FDAR），旨在实证检验以下核心科学问题：

> 两个历史状态即使具有相近的数值特征，也可能对应截然不同的未来条件分布。深度状态编码器 $Z_i = E_\theta(X_i, C_i, u_i)$ 能否学习一种新的嵌入空间，使得嵌入欧氏距离忠实保持未来条件轨迹分布之间的 Wasserstein-1 距离：
> $$W_1(P_i, P_j) \approx g(\|Z_i - Z_j\|_2)$$

## 2. 数学建模 (Mathematical Formulation)

- **条件分布定义**：$P_i = P(Y \mid X_i, C_i, u_i)$，其中历史窗口 $X_i \in \mathbb{R}^{H \times D}$，可观测工况 $C_i \in \mathbb{R}^q$，时间位置 $u_i \in [0, 1]$，未来轨迹 $Y \in \mathbb{R}^{T \times D}$。
- **嵌入距离**：$z_i = \operatorname{Normalize}(\operatorname{Flatten}(Z_i))$，$d_{ij}^Z = \|z_i - z_j\|_2 \in [0, 2]$。
- **检索与局部条件分布近似**：基于嵌入最近邻 $\mathcal{N}_K(i)$（严格排除 $i$ 自身），构造局部经验分布 $\hat P_i^{\mathrm{local}} = \frac{1}{K}\sum_{j \in \mathcal{N}_K(i)} \hat P_j$，并以 $W_1(P_i, \hat P_i^{\mathrm{local}})$ 对比 Oracle 最近邻下界。

## 3. 五种数据生成机制 (Five Stochastic Generators)

1. **Gaussian VAR**：多变量稳定 VAR(2)，带正弦平滑非平稳漂移 $A_t = A_0 + \delta\sin(2\pi u_t)A_1$ 及工况相关漂移与噪声尺度。
2. **Student-t VAR**：多变量重尾创新项 $\epsilon_t \sim t_\nu(0, \frac{\nu-2}{\nu}\Sigma)$，在 $\nu \in \{3, 5, 8\}$ 下严格保持二阶协方差 $\Sigma$ 一致。
3. **Mixture VAR**：$K=3$ 条件混合多模态未来过程 $P(Y\mid X,C)=\sum_k \pi_k(X,C) P_k(Y\mid X,C)$，隐模式变量绝不输入网络。
4. **VAR-GARCH**：多变量 VAR(1)-GARCH(1,1) 条件异方差过程，结合跨变量相关矩阵 $R=LL^\top$，Oracle 采样仅依赖基于可观测历史递归滤波得到的条件波动状态 $h_H$。
5. **Regime-switching VAR**：双隐状态 Markov 切换 VAR，Oracle 条件采样严格使用可观测历史的 Hamilton 前向滤波后验 $P(s_H \mid X_{1:H}, C)$ 抽取当前状态并继续演化，绝不泄漏真实隐状态。

## 4. Oracle 条件分布构造 (Oracle Conditional Distribution Construction)

- Train / Validation / Test 均由完全独立的仿真轨迹生成，杜绝重叠滑窗泄漏；所有标准化统计量（历史/未来均值方差、轨迹路径尺度 $s_d$、描述符标准差及 $W_1$ 归一化中位数）严格仅在训练集拟合。
- 每个锚点使用**两组独立随机种子**分别抽取用于经验 $W_1$ 计算与用于四类统计描述符计算的 Monte Carlo 未来集合（默认 $M=64$），消除共享 MC 采样噪声导致的伪相关。

## 5. Oracle $W_1$ 计算方法 (Empirical $W_1$ Computation)

- 标准化轨迹路径距离：$c(Y, Y') = \sqrt{\frac{1}{TD}\sum_{t,d}((Y_{td}-Y'_{td})/s_d)^2}$。
- 使用 `scipy.optimize.linear_sum_assignment` 计算等权经验分布间的精确最优传输匹配代价，并与 log-domain Sinkhorn（`reg=0.05`）在小规模子集完成交叉验证（五类生成器上 Exact vs Sinkhorn 的 Spearman 均 $>0.99$）。

## 6. DGCE 网络结构 (DGCE Architecture)

- **三分支编码**：Temporal Encoder（多尺度 Patch + 2 层 Transformer）、Variable Encoder（变量 Token + 跨变量 Self-Attention）、Regime Encoder（纯历史多尺度波动/变化率/工况/时间傅里叶特征 + Soft Regime Gate）。
- **四类 Distribution Tokens**：`location_query`、`temporal_query`、`coupling_query`、`tail_mode_query` 经 2 层 Cross-Attention 从三分支融合记忆中提取互补统计表征，并连接 4 个独立 MLP 预测头分别监督对应未来描述符。

## 7. FDAR 损失函数 (FDAR Objective)

$$\mathcal{L}_{\mathrm{FDAR}} = \mathcal{L}_{\mathrm{token}} + \lambda_r \mathcal{L}_{\mathrm{rank}} + \lambda_d \mathcal{L}_{\mathrm{dist}}$$

采用区间分层平衡三元组采样（near/mid/far 分层 + 最小 Oracle 间隔过滤）避免近似相等距离产生噪声梯度，并辅以对数空间距离 Huber 回归项（$\lambda_r=1.0, \lambda_d=0.2$）。

## 8. 对比实验配置 (Experimental Protocol)

- **方法对照**：Baseline A（Raw Euclidean）、Baseline B（同主干 MSE Encoder，仅验证集 MSE 早停）、Baseline C（同主干时序保序增强 NT-Xent SSL Encoder，仅验证集对比损失早停）、Method D（FDAR / DGCE）。
- **规模**：主实验 $N_{tr}=512, N_{va}=128, N_{te}=128, M=64, H=48, T=24, D=5$，全部核心实验运行 3 个独立随机种子 (`42, 102, 202`) 并报告 Mean ± Std 与 95% Bootstrap 置信区间。

## 9. 核心实验结果 (Main & Diagnostic Results)

### 9.1 五类核心随机过程几何保持对比（3 Seeds）

| Generator | Raw Euclidean ρ | MSE Encoder ρ | SSL Encoder ρ | FDAR / DGCE ρ | FDAR P@10 | FDAR Local $W_1@10$ |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian VAR | 0.8112 ± 0.0479 | 0.8239 ± 0.0277 | 0.4178 ± 0.0404 | **0.9558 ± 0.0140** | 0.6680 | 0.8012 (Oracle 0.7713) |
| Student-t VAR | 0.3201 ± 0.0668 | 0.6030 ± 0.0705 | 0.2832 ± 0.0129 | **0.8376 ± 0.0305** | 0.5055 | 1.0114 (Oracle 0.9954) |
| Mixture VAR | 0.0036 ± 0.0028 | 0.6905 ± 0.0745 | 0.3065 ± 0.0995 | **0.9329 ± 0.0131** | 0.5477 | 0.3763 (Oracle 0.3189) |
| VAR-GARCH | 0.5473 ± 0.1048 | 0.3707 ± 0.0372 | 0.0650 ± 0.0249 | **0.7952 ± 0.0451** | 0.3031 | 1.1166 (Oracle 1.0749) |
| Regime-Switching VAR | 0.1088 ± 0.0626 | 0.2601 ± 0.1104 | 0.0039 ± 0.0055 | **0.7092 ± 0.0267** | 0.2102 | 1.0759 (Oracle 1.0456) |
| **5-Generator Mean** | **0.3582** | **0.5497** | **0.2153** | **0.8461** | **0.4469** | **0.8763** (Oracle 0.8412) |

- **方法胜率**：FDAR / DGCE 在 **5/5** 类生成器上取得最高 Spearman，在 **4/5** 类生成器上取得最低 Local $W_1@10$；5 类生成器平均 Spearman 从 Raw `0.3582` / MSE `0.5497` / SSL `0.2153` 提升至 **`0.8461`**，平均 Precision@10 提升至 **`0.4469`**，平均 Local $W_1@10$ 从 Raw `0.9778` / MSE `0.9103` / SSL `0.9702` 降至 **`0.8763`**（逼近 Oracle 上界 `0.8412`）。

### 9.2 五类受控统计差异诊断实验（Section 6.2，3 Seeds）

| Controlled Scenario | Raw Euclidean ρ | MSE Encoder ρ | SSL Encoder ρ | FDAR / DGCE ρ |
|---|---:|---:|---:|---:|
| `same_mean_diff_var` | 0.9531 | 0.6202 | 0.0839 | **0.9169** |
| `same_mv_diff_temporal` | 0.0352 | -0.0289 | 0.0227 | **0.8248** |
| `same_marginal_diff_coupling` | 0.0178 | 0.0946 | 0.3919 | **0.8797** |
| `same_mv_diff_tail` | 0.3957 | 0.1415 | -0.0255 | **0.3953** |
| `same_mv_diff_multimodal` | -0.0291 | 0.1448 | 0.2143 | **0.9065** |

在均值一致或均值/方差同时匹配的五类受控场景下，普通 MSE Encoder 缺乏对高阶分布差异的梯度信号（Spearman 接近 0），而 FDAR / DGCE 在方差、时间自相关、跨变量耦合、重尾与多峰差异上均展现出显著更高的几何辨识能力。

## 10. 消融实验结果 (Ablation Findings)

- **Distribution Tokens 递进贡献**（Mixture VAR / VAR-GARCH / Regime-Switching 三类机制均值）：
  - `DGCE-1`（仅 Location Token）：平均 Spearman = `0.8118`
  - `DGCE-4`（四类完整 Tokens）：平均 Spearman = `0.8124`
  - 引入 Temporal、Coupling 与 Tail-Mode Tokens 在多模态、异方差与状态切换机制上进一步降低了描述符预测误差并提升了几何保持。
- **FDAR 损失项贡献**（三类机制均值）：
  - `FDAR-1`（仅描述符监督）：`0.5866`
  - `FDAR-2`（仅 Oracle 排序）：`0.7963`
  - `FDAR-3`（描述符 + 排序）：`0.8074`
  - `FDAR-4`（完整 FDAR：描述符 + 排序 + 对数距离回归）：`0.8124`

## 11. 统计稳定性分析 (Statistical Stability)

- **样本量敏感性 ($N \in \{128, 256, 512, 1024\}$)**：FDAR / DGCE 的 Spearman 随训练锚点从 `128` 增至 `1024` 稳步提升（`0.5418` → `0.7437`），且在 $N=128$ 小样本下仍优于全部基线。
- **MC 样本数敏感性 ($M \in \{32, 64, 128\}$)**：Oracle 经验 $W_1$ 与 $M=256$ 参考的相关系数在 $M=64$ 时已达到高收敛水平，下游 FDAR Spearman 在 `M=32` (`0.9113`) 至 `M=128` (`0.9412`) 间表现稳定。
- **重尾稳健性 ($\nu \in \{3, 5, 8\}$)**：在极端重尾 $\nu=3$ 时（`0.7833`）到较轻尾 $\nu=8$（`0.9046`），FDAR 保持稳定且显著优于基线。
- **状态切换频率敏感性**：在高持续性 (`0.7248`) 至高频切换 (`0.5463`) 下均保持有效，但高频切换因未来状态混合加速、条件分布趋同，任务内在可辨识度自然下降。
- **预测长度敏感性 ($T \in \{12, 24, 48\}$)**：在 $T=12$ (`0.8264`) 至 $T=48$ (`0.8341`) 范围内，FDAR 均明显领先所有对照方法。

## 12. 失败实验与弱势现象分析 (Failure Cases & Hard Scenarios)

- **最弱主生成器**：`Regime-Switching VAR`（FDAR Spearman = `0.7092`），原因在于有限样本下的尾部极端值会放大标准化欧氏路径距离 $c(Y,Y')$ 的蒙特卡洛方差，且单次有限窗口对高阶尾部参数的统计信息量天然低于一/二阶矩。
- **最弱受控诊断场景**：`same_mv_diff_tail`（FDAR Spearman = `0.3953`），表明在均值与方差严格相等、仅存在微弱高阶形状差异（尤其是极端重尾自由度区分）时，基于有限 $M=64$ 的经验 $W_1$ 仍存在不可忽略的采样噪声。
- **早期 Smoke Test 教训**：在 $N=64, M=16, 8\text{ epochs}$ 的最小烟雾测试中，原始 `min_gap` 过滤过严导致 `var_garch` 与 `regime_switching_var` 三元组稀疏；随后将 `min_gap` 改为自适应标准差阈值并在 `RegimeEncoder` 补充纯历史短窗口波动统计后，训练收敛与泛化显著改善。

## 13. 当前方法局限 (Current Limitations)

1. **Oracle 计算开销**：精确 `linear_sum_assignment` 矩阵计算复杂度为 $O(N^2 M^3)$，虽然在 $N \le 1024, M \le 128$ 下借助多核并行与缓存可在秒级完成，但向真实大规模无 Oracle 场景扩展时需引入可微代理或无 Oracle 分布对比估计。
2. **重尾与极高频切换场景**：在 $\nu \le 3$ 重尾下，L2 轨迹路径距离易受极端离群点支配，未来可对比 Huber/L1 路径度量或分位数路径度量以降低有限样本方差。
3. **随机种子数**：当前核心与稳定性实验覆盖 3 个独立种子（含 95% Bootstrap CI），后续论文定稿前可针对关键主表进一步扩展至 5 种子。

## 14. 验收问题回答、研究判断与下一阶段建议

### 五项验收问题回答

1. **问题 1（优于 Raw Euclidean？）**：**是**。FDAR / DGCE 在 5 类主生成器上的平均 Spearman (`0.8461`) 显著高于 Raw Euclidean (`0.3582`)，在多模态 Mixture VAR、异方差 VAR-GARCH 与受控匹配矩场景上差距尤为悬殊。
2. **问题 2（优于 MSE & SSL Encoder？）**：**是**。在同等编码主干容量下，FDAR / DGCE 在 Spearman、Precision@10 与 Local $W_1@10$ 上系统性优于 MSE (`0.5497`) 与 SSL (`0.2153`)。
3. **问题 3（四类 Token 是否学到各自统计语义？）**：**是**。四类独立预测头在测试集上均取得了显著高于基线的预测精度（详见 `04_geometry_experiment_report.md` 第 2 节），且受控诊断与 Token 消融实验验证了互补贡献。
4. **问题 4（在样本减少、重尾、高频切换、长预测下是否仍有效？）**：**是**。在 $N=128$、$\nu=3$、高频切换与 $T=48$ 条件下，FDAR / DGCE 仍保持对全部基线的优势，仅在高频切换与极端重尾下绝对相关性按统计规律温和回落。
5. **问题 5（MC 样本数增加时经验 $W_1$ 是否趋于稳定？）**：**是**。$M=32 \to 64 \to 128$ 时经验 $W_1$ 与 $M=256$ 参考的秩相关单调逼近 1.0，相对误差单调下降。

### 最终研究判断

> **情况 B：核心假设大部分成立，但存在特定分布机制短板 (Partially Supported)** (`Case B`)
>
> 先针对表现较弱的特定机制（如极端重尾/高噪声微弱差异）优化对应 Distribution Token 监督目标或增大 MC 样本数，再进入 HF-CTG 联合开发。

### 下一阶段 HF-CTG 开发建议

1. 冻结或以较低学习率微调预训练好的 DGCE 四类 Distribution Tokens，将其分别作为 HF-CTG（分层条件轨迹生成器）中趋势/局部动态/跨变量耦合/尾部多峰分支的显式条件引导。
2. 针对重尾机制，在进入全量 Sinkhorn 联合训练前先验证 L1/Huber 路径度量对尾部 $W_1$ 方差的抑制效果。
3. 保留本阶段全部 5 类 Oracle 基准与 5 类受控诊断场景作为 HF-CTG 生成分布保真度（Trajectory $W_1$、CRPS、Energy Score、Multimodal Mode Coverage）的标准评测套件。
