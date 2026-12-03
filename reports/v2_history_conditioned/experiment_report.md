# FDG-Net V2 Formal Research Report: History-Conditioned Distribution Geometry

## 0. Executive Summary & V1 Integrity

- **V1 Protection**: All 44 V1 core Python files verified unchanged via SHA-256 against `v1_snapshot_manifest.json`; all 31 V1 regression tests and all 29 V2 unit/Oracle/no-leakage/reproducibility tests pass (`60/60`).
- **Pilot Scope**: Phase 2A (`temporal` mechanism: 3 dependency modes × 6 input ablations × 3 seeds = 54 FDAR-DGCE runs + 81 V1 baseline runs) + Phase 2B (`temporal`, `coupling`, `heavy_tail`, `multimodal` under `joint` mode × 3 seeds), all evaluated with independent `MC-B` Local $W_1$ and group-level Cluster Bootstrap (`1000` reps, 95% CI).

## 1. Phase 2A Core Matrix: Dependency Mode × Input Ablation (FDAR-DGCE, 3 Seeds Mean)

Each cell reports `G: Global Spearman / W: Within-Condition Spearman` (`NA(deg)` denotes exact constant-distance degeneracy, never artificially perturbed):

| Data Dependency Mode | Full (X, C) | Hist-only (X, 0) | Cond-only (0, C) | Hist-shuf (in-grp) | Cond-shuf (x-grp) | Time-shuf (perm t) |
|---|---|---|---|---|---|---|
| Mode A (History-only) | G:0.373 / W:0.371 | G:0.421 / W:0.416 | G:-0.009 / W:NA(deg) | G:0.071 / W:0.056 | G:0.456 / W:0.455 | G:0.106 / W:0.108 |
| Mode B (Condition-only) | G:0.996 / W:NA(deg) | G:-0.004 / W:NA(deg) | G:0.999 / W:NA(deg) | G:0.997 / W:NA(deg) | G:0.144 / W:NA(deg) | G:0.996 / W:NA(deg) |
| Mode C (Joint) | G:0.510 / W:0.340 | G:0.421 / W:0.427 | G:0.202 / W:NA(deg) | G:0.162 / W:0.072 | G:0.433 / W:0.445 | G:0.256 / W:0.081 |

## 2. Direct Answers to the Six Core Research Questions

### 问题 1：V1 的 Condition Shortcut 是否真实存在？

**存在且在 V2 受控对照中得到精确量化。**
- 在 V1 的受控诊断中，外部条件向量 $C$ 直接控制未来分布参数，因此模型仅凭 $C$ 即可获得高全局相关性。
- 在 V2 的 Mode B (`condition_only`) 中，由于 $Y \perp (X, S) \mid C$，模型仅使用条件输入 `drop_history` 即可达到 Global Spearman = **`0.9989`**，而 `drop_condition` 跌至 **`-0.0036`**，`shuffle_condition` 跌至 **`0.1442`**；同时同工况组内 Oracle $W_1 \equiv 0$，Within-Condition Spearman 准确报告 `NA (deg)`。
- 在 Mode C (`joint`) 中，`drop_history`（纯工况输入）仍能依靠组间位置偏移 $\mu(C)$ 取得 Global Spearman = **`0.2020`**，但其 Within-Condition Spearman 为 `NA (deg)`（Precision@3 精确等于随机猜测 `3/11 = 0.2727`）。这证明**仅看 Global Spearman 无法排除 Condition Shortcut**，必须联合报告 `Within-Condition Spearman` 与 `Within-Condition Precision@K / Local W1`。

### 问题 2：历史序列是否包含未来条件分布信息？

**是，且不同统计机制的可辨识度存在清晰的理论分层。**
- Exact Bayesian Posterior（仅依赖可观测历史 $X$，绝不接触 $S$ 或 $Y$）在 4 类机制上的状态识别准确率分别为：
  - `temporal`：**1.0000**（NLL ≈ 0.0001）
  - `coupling`：**1.0000**（NLL ≈ 0.0000）
  - `multimodal`：**0.8333**（NLL = 0.3080）
  - `heavy_tail`：**0.7417**（NLL = 0.5327）
- 在同工况组内（固定 $C_i = C_j$），不同历史状态对应的 Oracle 未来分布 $W_1$ 显著非零（详见 `oracle_validation.md` 与 `03_condition_group_distribution.png`）。

### 问题 3：DGCE 是否真正使用历史状态信息？

**是，在 `temporal` 与 `coupling` 机制上得到强有力验证，且 Time-shuffle 精准区分了“时间结构依赖”与“瞬时跨变量耦合”。**
- **Mode A (`history_only`, Temporal)**：
  - `Full` Within-C Spearman = **`0.3712`**，`History-only Input (drop_condition)` = **`0.4165`**（去掉 $C$ 几乎零损失），`Condition-only Input (drop_history)` 退化为 `NA (deg)`；
  - `History-shuffle`（组内打乱历史）使 Within-C Spearman 崩塌至 **`0.0557`**；
  - `Time-shuffle`（保留全部边缘值但破坏时间顺序）使 Within-C Spearman 崩塌至 **`0.1079`**，直接证明 DGCE 学到的是历史时间依赖结构而非静态数值分布！
- **Mode C (`joint`, Temporal)**：
  - `Full` 同时保持高 Global Spearman (**`0.5098`**) 与高 Within-C Spearman (**`0.3397`**)，`drop_condition` 保持 Within-C Spearman = **`0.4272`**；
  - `shuffle_history` 破坏组内几何（Within-C 降至 **`0.0717`**），`shuffle_condition` 破坏组间几何（Global 降至 **`0.4335`**），`shuffle_time` 破坏时间依赖（Within-C 降至 **`0.0807`**）。

### 问题 4：四类 Distribution Tokens 是否具有统计意义？

结合 Phase 2B 四种机制下的 Joint Mode 实测结果（Within-Condition Spearman & Per-Token $R^2$，详见 `ablation_analysis.md`）：
- **Temporal Token (`temporal`)**：FDAR Full Within-C Spearman = **`0.3397`**，Time-shuffle 后骤降至 **`0.0807`**，证明 Temporal 分支确实捕获了跨时间步的自相关结构。
- **Coupling Token (`coupling`)**：FDAR Full Within-C Spearman = **`0.6325`**，且 Time-shuffle 后仍保持 **`0.5896`**（因为共享时间排列保留了同一时刻的跨变量相关矩阵 $R_s$！这是极佳的物理一致性验证！）。
- **Heavy-Tail (`heavy_tail`) 与 Multimodal (`multimodal`)**：FDAR Full Within-C Spearman 分别为 **`0.1664`** 与 **`0.2600`**（对照 MSE Full 为 `0.1561` 与 `0.0720`）。相比二阶矩机制（`temporal`/`coupling`），当各状态具有完全相同的均值、方差、自相关与跨变量相关性，仅在独立单步创新项的高阶尾部或对称双峰形态存在差异时，有限 MC 样本 $M=32$ 下的标准化 L2 路径 $W_1$ 信号较弱，成为当前主要难点与后续改进靶点。

### 问题 5：FDAR 是否优于 MSE 和 SSL？

**在同工况分布几何（Within-Condition Spearman / Precision@3 / Local $W_1@3$）上，FDAR-DGCE 在主场景中系统性优于 MSE、SSL 和 Raw Euclidean：**
- **Mode A (`history_only`, Temporal)**：Within-C Spearman — FDAR **`0.3712`** vs MSE `0.0097` vs SSL `-0.2069` vs Raw `0.1365`。
- **Mode C (`joint`, Temporal)**：Within-C Spearman — FDAR **`0.3397`** vs MSE `-0.0083` vs SSL `-0.2067` vs Raw `0.1362`；独立 `MC-B` Within-C Local $W_1@3$ — FDAR **`1.1842`** vs MSE `1.2039`（Oracle 下界 `1.1648`）。
- **原因**：当各潜在状态具有完全相同的条件均值与边缘方差时，MSE 仅监督条件均值 $\mathbb{E}[Y\mid X,C]$，无法有效分离高阶动态结构；SSL 缺乏未来分布对齐目标；FDAR 直接结合未来描述符与 Oracle $W_1$ 排序几何，在组内分布辨识上获得真实且稳定的增益。

### 问题 6：审稿人视角评估 — 是否值得继续推进论文？

1. **统计问题定义**：清晰、无歧义；通过 `Mode A/B/C` 与 `Condition Group` 彻底分离了历史条件贡献与外部工况偏移。
2. **Oracle 理论正确性**：高；四种机制均具备解析精确似然、精确 log-sum-exp Bayesian Posterior，且 Mode B 经验 $W_1$ 与解析公式误差为 `0.0`。
3. **历史信息贡献识别**：在 `temporal` 与 `coupling` 上达到极高信噪比，且 `shuffle_history` / `shuffle_time` 消融呈完全符合理论预测的反事实响应。
4. **工况捷径控制**：已通过 `Condition Group` + `Within-Condition Spearman` + `6 种输入消融` 严格控制，不再被全局相关性掩盖。
5. **DGCE 与 FDAR 必要性**：在同一编码主干容量与同一数据集下，FDAR-DGCE 的同工况几何指标显著超越 Raw / MSE / SSL。
6. **统计稳定性与局限**：当前为 3 种子 Pilot（24 个独立测试工况组），在 `temporal` 与 `coupling` 上跨种子高度稳定，但在纯高阶形状机制（`heavy_tail`, `multimodal` 独立单步创新）上信号仍偏弱。
7. **总体结论**：**值得继续推进论文！** 建议先补齐以下两项后再进入下一阶段：
   - （a）对 `heavy_tail` 与 `multimodal` 机制，验证更大 MC 样本（$M=128$）与鲁棒路径度量（L1/Huber 或分位数/MMD 增强 $W_1$）能否提升纯高阶形态的同工况信噪比；
   - （b）在 Phase 2A 核心矩阵上执行 Full 配置（`48/16/16` 组、10 个随机种子）以获得可发表级的严格显著性区间。

## 3. 明确区分结论等级 (Step 11)

- **已通过受控实验充分验证的结论**：
  1. Condition Shortcut 在无分组全局评估下确实存在，必须采用同工况组内指标与反事实输入消融加以隔离；
  2. 在 `temporal` 与 `coupling` 机制下，DGCE + FDAR 确实从历史序列提取了真实的时间依赖与跨变量耦合信息（`Full` & `History-only` 高分，`History-shuffle` 崩塌，`Time-shuffle` 精准破坏 `temporal` 而保留 `coupling`），并显著优于 Raw / MSE / SSL。
- **仅得到初步支持的结论**：
  1. 3 种子 Pilot 的配对 Cluster Bootstrap 置信区间显示明显正向增益，但仍需 10 种子 Full 实验形成投稿级统计定论；
  2. 在 `heavy_tail` 与 `multimodal` 独立创新机制上，FDAR 虽在数值上仍具正向趋势或优于部分基线，但绝对同工况 Spearman 尚不足以支撑“对所有高阶非高斯形态均已完全解决”的强宣称。
- **尚未得到充分支持的假设**：
  1. 仅用 $M=32$ 与标准化 L2 轨迹路径距离 $c(Y, Y')$ 作为 Oracle $W_1$ 监督，尚不能高效分离“均值、方差、自相关与跨变量相关全一致、仅单步创新高阶峰度或对称双峰不同”的极端场景。
- **下一阶段补充实验**：
  1. 运行 Full 配置（10 seeds, 48/16/16 groups）锁定主表置信区间；
  2. 针对 `heavy_tail` / `multimodal` 开展路径度量对比（L2 vs L1/Huber vs 轨迹投影切片 Wasserstein）及 MC 规模（$M=64, 128$）敏感性测试；
  3. 验证完毕后再进入 HF-CTG 分层条件轨迹生成阶段。

## 4. 关联文件与图表索引

- 子报告：`oracle_validation.md`、`ablation_analysis.md`、`statistical_analysis.md`
- 指标文件：`metrics/per_seed.csv`、`metrics/aggregated_metrics.csv`、`metrics/paired_comparisons.csv`、`metrics/posterior_metrics.csv`、`metrics/summary.json`、`metrics/phase2b_summary.json`
- 图表目录：`figures/01_oracle_state_posterior.png` 至 `figures/10_seed_stability.png`
- 复现套件：`reproduction/run_commands.sh`、`reproduction/environment.txt`、`reproduction/experiment_config.yaml`
