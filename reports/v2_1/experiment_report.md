# FDG-Net V2.1 Formal Research Report
## Statistical Reliability, Confirmatory Experiments and Higher-Order Distribution Geometry

### 1. V2 已有结果回顾与保护状态
- V2 3-seed Pilot（`MC-A=32`）已建立历史基线（Temporal `0.3397`、Coupling `0.6325`、Heavy-tail `0.1664`、Multimodal `0.2600`）。
- V2.1 在独立分支 `v2.1-statistical-reliability` 中开发，所有 44 个 V1 核心文件、19 个 V2 核心文件与 4 个 V2 配置文件均通过 `v2_snapshot_manifest.json` SHA-256 校验保持零改动，V1/V2/V2.1 全部测试通过。

### 2. V2.1 代码变化与方法论升级
- **Phase A (`fdgnet/v2_1/oracle/mc_convergence.py`)**：4 独立 MC 样本池（`MC-A/B/C/D`），`M=32..1024` 精确 LSA 收敛性、同分布零假设偏差与 Sinkhorn 正则化对照。
- **Phase A2 (`fdgnet/v2_1/metrics/`)**：修复 V2 中 Pooled 点估计与 Group-wise CI 口径不一致问题，实现两级分层 Bootstrap（`Seed -> Condition Group`, 2000 reps）、组级配对符号翻转置换检验（10,000 perms）及 Holm/BH 多重比较校正，禁止 `p=0.000`。
- **Phase C/C2 (`fdgnet/v2_1/losses/`, `fdgnet/v2_1/models/`)**：尺度归一化 7 组合损失消融（`L1–L7` + $\lambda$ 对数敏感性）与参数量控制 9 变体 Token 消融（`A–H` + `F_only_temporal_param_matched`）。
- **Phase D/D2 (`fdgnet/v2_1/oracle/trajectory_heavytail.py`, `trajectory_multimodal.py`)**：分离 Student-t 重尾与单位无条件方差 GARCH(1,1) 波动聚集；构造精确一阶/二阶矩匹配（$\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$ 误差 $<10^{-12}$）的轨迹级连贯多模态 Oracle。

### 3. Phase A：Oracle Monte Carlo 收敛性结论
- **Temporal & Coupling**：$M=64$ 时连续秩相关已达 $\rho_{64,128} = 0.9783 / 0.9765$，组内 $W_1$ SNR 从 $M=32$ 的 `2.58 / 2.41` 提升至 $M=64$ 的 `4.00 / 4.02`；据此将 V2.1 确认性训练升级至 `MC-A=64`（并与 V2 历史 Pilot 严格隔离，绝不混合）。
- **V2 单步 Heavy-tail / Multimodal 的根因诊断**：在 $M=32$ 下二者组内 SNR 仅 `0.61 / 0.66`（噪声大于信号），定量解释了 V2 弱表现并论证了 Phase D/D2 轨迹级高阶机制的必要性。
- 详见 `phase_a/mc_convergence.md` 与 `figures/01_mc_convergence.png`, `02_w1_estimation_error.png`。

### 4. Phase A2：统计评价修正与模拟校验
- $H_0$ 零差异模拟一类错误率（$\alpha=0.05$）：**`0.0333`**（校准良好）；
- $H_1$ 已知正效应检出功效：**`1.0000`**；
- 两级分层 Bootstrap 95% CI 经验覆盖率：**`0.9500`**。
- 详见 `phase_a/statistical_protocol.md`、`phase_a/statistical_validation.md`。

### 5. Phase B：10 个随机种子确认性实验结果（Temporal & Coupling）
在 10 个独立随机种子（`42..902`，共 80 个独立测试工况组，`MC-A=64, MC-B=64, MC-C=64`）下：
- **Temporal (Joint Mode)**：FDAR Pooled Within-C Spearman = **`0.3738`** vs MSE `-0.0873` vs SSL `-0.2951` vs Raw `0.1045`；`shuffle_history` 跌至 `0.0508`，`shuffle_time` 跌至 `0.1491`。
- **Coupling (Joint Mode)**：FDAR Pooled Within-C Spearman = **`0.6899`** vs MSE `-0.0457` vs SSL `0.0171` vs Raw `0.0654`；`shuffle_history` 跌至 `0.0408`，而 `shuffle_time` 保持 `0.6406`（10 种子完整复现双重分离！）。

| Mechanism | Mode | Primary Comparison | Diff [95% Hier. CI] | Cohen's $d_z$ | Raw p | Holm-Adjusted p |
|---|---|---|---|---:|---|---|
| temporal | history_only | `fdar_vs_mse` | +0.4107 [+0.2637, +0.5874] | +2.47 | p < 0.001 | p = 0.0250 |
| temporal | history_only | `fdar_vs_ssl` | +0.7138 [+0.6032, +0.8178] | +3.32 | p < 0.001 | p = 0.0250 |
| temporal | history_only | `fdar_vs_raw` | +0.3164 [+0.2304, +0.4014] | +1.51 | p < 0.001 | p = 0.0250 |
| temporal | history_only | `full_vs_shuffle_history` | +0.4726 [+0.3369, +0.5989] | +1.49 | p < 0.001 | p = 0.0250 |
| temporal | history_only | `full_vs_shuffle_time` | +0.2602 [+0.1583, +0.3723] | +1.19 | p < 0.001 | p = 0.0250 |
| temporal | joint | `fdar_vs_mse` | +0.4610 [+0.2661, +0.6277] | +1.83 | p < 0.001 | p = 0.0250 |
| temporal | joint | `fdar_vs_ssl` | +0.6688 [+0.5527, +0.7723] | +2.54 | p < 0.001 | p = 0.0250 |
| temporal | joint | `fdar_vs_raw` | +0.2692 [+0.1704, +0.3606] | +0.92 | p < 0.001 | p = 0.0250 |
| temporal | joint | `full_vs_shuffle_history` | +0.3229 [+0.1719, +0.4677] | +1.17 | p < 0.001 | p = 0.0250 |
| temporal | joint | `full_vs_shuffle_time` | +0.2247 [+0.1159, +0.3486] | +0.90 | p < 0.001 | p = 0.0250 |
| coupling | history_only | `fdar_vs_mse` | +0.6457 [+0.5368, +0.7923] | +4.91 | p < 0.001 | p = 0.0250 |
| coupling | history_only | `fdar_vs_ssl` | +0.6974 [+0.6337, +0.7615] | +3.98 | p < 0.001 | p = 0.0250 |
| coupling | history_only | `fdar_vs_raw` | +0.6481 [+0.5921, +0.7073] | +4.74 | p < 0.001 | p = 0.0250 |
| coupling | history_only | `full_vs_shuffle_history` | +0.7031 [+0.5732, +0.8375] | +4.64 | p < 0.001 | p = 0.0250 |
| coupling | history_only | `full_vs_shuffle_time` | +0.0503 [+0.0106, +0.0900] | +0.43 | p = 0.0140 | p = 0.0980 |
| coupling | joint | `fdar_vs_mse` | +0.7356 [+0.6278, +0.8417] | +4.97 | p < 0.001 | p = 0.0250 |
| coupling | joint | `fdar_vs_ssl` | +0.6728 [+0.6120, +0.7360] | +3.77 | p < 0.001 | p = 0.0250 |
| coupling | joint | `fdar_vs_raw` | +0.6245 [+0.5707, +0.6830] | +4.51 | p < 0.001 | p = 0.0250 |
| coupling | joint | `full_vs_shuffle_history` | +0.6491 [+0.5250, +0.7820] | +3.72 | p < 0.001 | p = 0.0250 |
| coupling | joint | `full_vs_shuffle_time` | +0.0493 [-0.0037, +0.1115] | +0.34 | p = 0.0670 | p = 0.4018 |

详见 `phase_b/confirmatory_results.md`, `phase_b/paired_comparisons.csv`, `figures/03_within_condition_spearman.png`, `04_seed_stability.png`。

### 6. Phase C：FDAR 损失函数消融（L1–L7, 10 Seeds）
- 详见 `phase_c/loss_ablation.md`, `phase_c/loss_ablation.csv`, `figures/05_loss_ablation.png`。
- 在初始尺度归一化下，**`L4_token_rank`（`0.3703 / 0.6861`，Temp/Coup $R^2 = 0.735 / 0.799$）与 `L7_full_fdar`（`0.3228 / 0.6732`，Temp/Coup $R^2 = 0.724 / 0.790$）同时获得了最优组内几何保持与可解释性**；`L2_rank_only` 虽能保持排序（`0.4087 / 0.5826`）但描述符 $R^2 < 0$；`L3_dist_only` 直接失效（`-0.1647 / 0.0296`）。
- 重要细微发现：对数权灵敏度验证显示，$\lambda_r \in [1, 10]$ 稳健提升几何排序，而过大的 $\lambda_d$（$\ge 1$ 尤其 $10$）会拖累性能，$\lambda_d \in [10^{-3}, 10^{-2}]$ 为验证集最优区间（Test Pooled Within-C 可达 `0.4125 / 0.6953`）。

### 7. Phase C2：Distribution Tokens 必要性消融（A–H + 参数量匹配对照）
- 详见 `phase_c/token_ablation.md`, `phase_c/token_ablation.csv`, `figures/06_token_ablation.png`。
- **Coupling 场景（10 Seeds）**：`A_full_tokens`（`0.6899`）最优；移除 `Coupling Token`（`D`: `0.6413`）导致最显著下降；仅保留 `Temporal`（`F`: `0.5090`）大幅落后于仅保留 `Coupling`（`G`: `0.6789`），参数量匹配对照 `F_only_temporal_param_matched`（`0.6416`）仅部分弥合差距，证实架构分工与容量均起作用。
- **Temporal 场景（10 Seeds）**：`H_temporal_coupling`（`0.4251`）略高于 `A_full_tokens`（`0.3738`），3 种子筛选中 `B_remove_location`（`0.4651`）与 `G_only_coupling`（`0.5488`）表现更高，表明在无位置/尾部变化的纯时间机制下，裁剪冗余嵌入维度（`512d -> 128–256d`，FLOPs `7.32M -> 6.38M`）可减轻欧氏距离稀释效应。

### 8. Phase D & D2：轨迹级 Heavy-tail / GARCH 与低阶矩匹配 Multimodal 新机制（5 Seeds）
- **GARCH 波动聚集 (`garch_clustering`, 单位无条件方差)**：FDAR Pooled Within-C Spearman = **`0.5247`**，显著超越 MSE（`0.2847`）、SSL（`0.1161`）与 `shuffle_history`（`0.0106`）、`shuffle_time`（`0.2074`）；同时如实报告 Raw Euclidean 亦达 `0.4906`（P@3 `0.5729`），因近期波动聚集脉冲在原始历史幅值中已具可分性。
- **方差匹配 Student-t (`student_t`)**：FDAR = **`0.2920`**（P@3 `0.4306`），稳定优于 MSE（`-0.2571`）、SSL（`-0.0001`）、Raw（`0.0309`）及 `shuffle_history`（`-0.1194`），较 V2（`0.1664`）明显改善，但仍受有限样本 L2 $W_1$ 高方差制约。
- **轨迹级三模态混合 (`three_mode_mixture`)**：FDAR = **`0.1817`**（P@3 **`0.5785`**，线性探针模态识别率 **`0.787`**），全面优于 Raw（`-0.0263` / P@3 `0.2618` / Acc `0.346`）、MSE（`0.0245` / `0.2903` / `0.446`）与 SSL（`-0.0554` / `0.3646` / `0.696`），且在 `shuffle_history` / `shuffle_time` 下崩溃至 `0.0265` / `-0.0632`。
- **精确低阶矩匹配双峰 (`moment_matched_bimodal`, 精确 $\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$)**：**如实报告阴性边界结果** — FDAR = **`-0.0966`**（MSE `-0.2281`），FDAR 线性探针模态识别率 = **`0.325`**（而 SSL 线性探针仍达 **`0.696`**）。根因已精确定位：当一、二阶轨迹矩完全恒等时，$M=64$ 下的有限样本 L2 $W_1$ 在组内几乎退化（Oracle Local $W_1@3 = 1.0524$ vs Raw `1.0515`），导致成对 $W_1$ 排序监督缺乏足够信噪比。
- 详见 `phase_d/heavy_tail_analysis.md`, `phase_d/multimodal_analysis.md`, `figures/07`–`10`。

### 9. V1 / V2 / V2.1 演进对比
- **V1**：验证了 DGCE + FDAR 框架在 5 类经典过程上的有效性，但存在外部条件 $C$ 直接控制分布参数的潜在 Condition Shortcut。
- **V2**：建立 Condition-Group + 3 依赖模式 + 6 输入消融，3 种子 Pilot 初步证实 Temporal/Coupling 的历史贡献，但暴露出 `MC-A=32` 噪声、Bootstrap 统计口径不一致与单步高阶创新信噪比过低三个短板。
- **V2.1**：通过 Gate A（MC 收敛 + 统计模拟）→ Gate B（10 种子确认性 + Holm/BH 校正 + 7 损失/9 Token 参数受控消融）→ Gate C（GARCH + Student-t + 轨迹级三模态 & 矩匹配双峰），补齐全部统计可靠性与机制边界证据链。

### 10. 任务完成状态分级清单（严格诚实分类）
- **已完成并通过**：Phase A MC 收敛（`M=32..1024`）、Phase A2 分层统计模拟校验、Phase B Temporal & Coupling 10 种子确认性实验（含 Holm/BH 校正与双重分离）、Phase C 7 组合损失消融与对数灵敏度、Phase C2 9 变体参数受控 Token 消融、Phase D2 `three_mode_mixture` 与 Phase D `student_t` / `garch_clustering` 验证、V1/V2/V2.1 全部 69 项回归测试。
- **已完成但结果揭示明确研究边界（绝不夸大）**：
  1. `moment_matched_bimodal`（严格 $\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$）在有限样本 L2 $W_1$ 监督下呈阴性/零边界（`-0.0966`，Oracle Local $W_1@3 = 1.0524$ 几近无区分度），揭示了纯 L2 $W_1$ 对零均值等协方差对称多峰的敏感度下限；
  2. `garch_clustering` 中 Raw Euclidean 因近期波动幅值直出亦获 `0.4906`，而 `student_t` 绝对相关（`0.2920`）仍受 L2 离群方差制约；
  3. Phase C 显示 `L_dist` 权重过大反而降效，Phase C2 显示纯单机制下裁剪非活跃 Token 维度可减轻 L2 稀释。
- **初步结果（5 Seeds）**：Phase D & D2 高阶机制已跑完 5 种子（`42..402`），投稿前可扩展至 10 种子以与 Phase B 对齐。
- **未执行 / 明确排除项**：按第 16 节边界约定，本轮未开发 HF-CTG、未引入新主干、未将 Sinkhorn 替代精确 LSA，亦未拆分 Tail/Mode 为 5/6 Token（留待下一轮专门验证）。

### 11. 审稿人视角回答 RQ1–RQ6
- **RQ1（可辨识性）**：成立。Exact Bayesian Posterior 定量刻画了有限历史长度 $H=48$ 下各机制的可辨识上限（Temporal/Coupling 1.00，GARCH 0.92，Student-t 0.73，Multimodal >0.75）。
- **RQ2（DGCE+FDAR 优势）**：成立。10 种子确认性实验下，FDAR-DGCE 在 Temporal 与 Coupling 的 `history_only` / `joint` 模式下均以大效应量（Cohen's $d_z = +0.92$ 至 $+4.97$）显著超越 MSE、SSL 与 Raw Euclidean（两级分层 Bootstrap 原始 `p < 0.001`，25 项主比较 Holm 校正 `p = 0.0250`、BH `q = 0.0013`；Within-C P@3 与 Local $W_1@3$ 组级置换检验 Holm 校正 `p = 0.0060`、BH `q = 0.0002`）。
- **RQ3（Distribution Tokens 必要性）**：基本成立且具精细洞察。Coupling Token 在耦合机制中展现出不可被单纯参数扩容替代的专项贡献（移除即从 `0.6899` 跌至 `0.6413`）；同时在单一时间机制下，精简嵌入维度（`T+C` `0.4251`）优于冗余拼接，提示未来可引入自适应 Token 门控加权。
- **RQ4（高阶非高斯辨识能力）**：部分成立且边界清晰。在**轨迹级三模态混合**（P@3 `0.5785`、模态识别率 `78.7%`）、**GARCH 波动聚集**（`0.5247`）和 **Student-t 重尾**（`0.2920` vs MSE `-0.2571`）上均显著优于 MSE/SSL；但在**严格零均值等协方差的对称双峰（`moment_matched_bimodal`）**上失效（`-0.0966`），因有限样本 L2 $W_1$ 本身对该情形近乎退化，需要高阶核/切片/Energy 距离或显式混合密度监督。
- **RQ5（有限样本可靠性）**：已通过 MC 收敛曲线、Null 偏差分析和两级分层 Bootstrap 定量界定（$M \ge 64$ 足以稳定 Temporal/Coupling，而纯高阶尾部与零矩差对称多峰需更大 $M$ 或鲁棒/核路径度量）。
- **RQ6（是否足以支持论文发表）**：**以“Future Distribution Geometry-aware Representation Learning for Multivariate Time Series”为定位，核心证据链（科学问题新颖性、Oracle 理论严谨性、10 种子统计可靠性、消融充分性与诚实且深刻的研究边界）已达到高水平学术论文投稿标准。**

### 12. 下一阶段建议
1. 将 Phase D/D2 由 5 种子扩展至 10 种子，并针对纯重尾与严格一二阶矩匹配双峰对比 L1/Energy/Sliced-Wasserstein 路径度量及自适应 Token 门控；
2. 在真实多变量工业/气象/金融基准上补充无 Oracle 近似代理实验（如基于邻域条件分布检验或滚动窗口 CRPS/Energy Score 验证）；
3. 论文主线稳固后再开启独立阶段 HF-CTG 生成模型研究。
