# FDG-Net V2.2.1 — Finite-Sample Error Decomposition and Ranking Stability Analysis

> **Epistemic Hygiene Notice**: 本报告严格区分三类陈述：**(A) 严格成立的确定性度量命题**、**(B) 依赖显式统计假设的概率界**、以及 **(C) 有限样本实验观察与适用边界**。任何需要额外正则/尾分布假设的推导均显式列出假设条件，绝不将经验观察或启发式代理写成无条件定理。

---

## 1. 符号与同工况研究对象定义

固定运行工况 $C = c$，记长度为 $H$ 的有限历史窗口为 $X_i \in \mathbb{R}^{H \times D_x}$，理想无限历史观测为 $X_i^\infty$。对应的未来多变量条件轨迹分布记为：

$$
P_{H,i}^c := P(Y \mid X_i, C=c), \qquad P_{\infty,i}^c := P(Y \mid X_i^\infty, C=c).
$$

在同工况锚点对 $(i, j)$（满足 $C_i = C_j = c$）上，定义以下四个距离量：

1. **理想无限历史真实 $W_1$ 距离**：$d_\infty(i, j) := W_1(P_{\infty,i}^c, P_{\infty,j}^c)$；
2. **有限历史 $H$ 真实 $W_1$ 距离**：$d_H(i, j) := W_1(P_{H,i}^c, P_{H,j}^c)$；
3. **有限样本 $M$ 经验估计距离**：$\hat{d}_{H,M}(i, j) := \widehat{W}_1^{(M)}(\hat{P}_{H,i}^{c,(M)}, \hat{P}_{H,j}^{c,(M)})$（或一致的 Debiased Sinkhorn 散度估计 $\hat{S}_\varepsilon^{(M)}$；下述度量三角不等式针对严格满足三角不等式的 $W_1$ 给出，对 $S_\varepsilon$ 需附注其非度量残差）；
4. **深度表示嵌入距离**：$d_Z(i, j) := \|f_\theta(X_i) - f_\theta(X_j)\|_2$（主模型严格采用 `History-Only`，离散工况 ID 绝不输入编码器）。

---

## 2. 严格确定性三项误差分解（Proposition 1 & 2）

### Proposition 1（逐对三项三角不等式分解 — **严格成立**）

对任意同工况锚点对 $(i, j)$ 及任意实值距离/非负统计量 $d_Z, \hat{d}_{H,M}, d_H, d_\infty \in \mathbb{R}_{\ge 0}$，由实数绝对值三角不等式恒有：

$$
|d_Z(i,j) - d_\infty(i,j)|
\le
\underbrace{|d_Z(i,j) - \hat{d}_{H,M}(i,j)|}_{\text{Term I: 表示拟合与优化残差}}
+
\underbrace{|\hat{d}_{H,M}(i,j) - d_H(i,j)|}_{\text{Term II: 有限未来采样 } M \text{ 估计误差}}
+
\underbrace{|d_H(i,j) - d_\infty(i,j)|}_{\text{Term III: 有限历史截断 } H \text{ 误差}}.
$$

**证明**：直接对恒等式
$$
d_Z(i,j) - d_\infty(i,j)
= \big(d_Z(i,j) - \hat{d}_{H,M}(i,j)\big)
+ \big(\hat{d}_{H,M}(i,j) - d_H(i,j)\big)
+ \big(d_H(i,j) - d_\infty(i,j)\big)
$$
应用两次三角不等式即得。该式无需任何分布假设，已在 `fdgnet/v2_2_1/theory/ranking_error.py` 的 `verify_three_term_decomposition` 与单元测试 `test_07` 中数值验证（最大违背量 $\le 0$）。$\square$

### Proposition 2（历史截断误差的 Wasserstein 传递界 — **严格成立**）

若 $d_H, d_\infty$ 均定义在 1-Wasserstein 度量 $W_1$ 上（假设相关分布具有有限一阶矩），则对任意 $(i, j)$ 恒有：

$$
|d_H(i,j) - d_\infty(i,j)|
= \left| W_1(P_{H,i}^c, P_{H,j}^c) - W_1(P_{\infty,i}^c, P_{\infty,j}^c) \right|
\le W_1(P_{H,i}^c, P_{\infty,i}^c) + W_1(P_{H,j}^c, P_{\infty,j}^c).
$$

**证明**：因为 $W_1$ 是有限一阶矩概率测度空间上的严格度量，由度量三角不等式：
$$
W_1(P_{H,i}^c, P_{H,j}^c) \le W_1(P_{H,i}^c, P_{\infty,i}^c) + W_1(P_{\infty,i}^c, P_{\infty,j}^c) + W_1(P_{\infty,j}^c, P_{H,j}^c),
$$
对称交换 $(H, \infty)$ 即得双向绝对值上界。$\square$

### 重要区分：逐对分解 vs 有限训练样本规模 $N$ 的泛化风险

上述 Proposition 1–2 是**固定编码器 $f_\theta$ 下的逐对确定性分解**；有限训练锚点数 $N$ 对学习到的编码器 $\hat{f}_N$ 的影响，不能直接“塞进”逐对三角不等式作为第四项，而应通过**统计学习超额风险分解**独立刻画：

$$
\mathcal{R}(\hat{f}_N) - \inf_{f \in \mathcal{F}} \mathcal{R}(f)
=
\underbrace{\big[\mathcal{R}(\hat{f}_N) - \widehat{\mathcal{R}}_N(\hat{f}_N)\big]}_{\text{有限训练样本 } N \text{ 泛化误差}}
+
\underbrace{\big[\widehat{\mathcal{R}}_N(\hat{f}_N) - \widehat{\mathcal{R}}_N(f^\star)\big]}_{\text{经验优化残差 } (\le 0 \text{ 对 ERM})}
+
\underbrace{\big[\widehat{\mathcal{R}}_N(f^\star) - \mathcal{R}(f^\star)\big]}_{\text{随机抽样波动}},
$$

其中 $\mathcal{R}(f)$ 为总体同工况排序期望风险，$\widehat{\mathcal{R}}_N(f)$ 为基于 $N$ 个训练锚点构造的经验排序风险。这一区分清晰对应 Phase D 的三因素实证解耦：
- 增大 $H$ 压缩 Term III（$W_1(P_{H,i}^c, P_{\infty,i}^c) \to 0$，表现为 Phase D 中 `gaussian_coupling` 从 $H=12$ 的 `0.590` 升至 $H=96$ 的 `0.787`）；
- 增大 $M$ 压缩 Term II（有限 MC 抽样噪声与正偏置下降）；
- 增大 $N$ 压缩有限样本泛化风险 $\mathcal{R}(\hat{f}_N) - \mathcal{R}(f^\star)$（表现为 Phase D 双因素表中 $N=128 \to 512$ 在 `gaussian_coupling` 上带来 `+0.360` 跃升，远大于固定 $N=128$ 时提升 $M$ 的 `+0.019`）。

---

## 3. 有限样本排序翻转概率界（Assumption-Dependent Bound）

考虑同工况三元组 $(i, j, k)$（满足 $C_i = C_j = C_k = c$），不失一般性设真实有限历史距离满足严格排序间隔：

$$
\Delta_{ijk} := d_H(i, k) - d_H(i, j) > 0.
$$

记单次样本规模 $M$ 的有限样本距离估计为 $\hat{d}_{H,M}(i, j), \hat{d}_{H,M}(i, k)$，定义三元组排序估计误差：

$$
\epsilon_{ijk} := \big(\hat{d}_{H,M}(i, j) - d_H(i, j)\big) - \big(\hat{d}_{H,M}(i, k) - d_H(i, k)\big).
$$

则经验排序发生翻转事件 $\{\hat{d}_{H,M}(i, j) > \hat{d}_{H,M}(i, k)\}$ **严格等价于** $\{\epsilon_{ijk} > \Delta_{ijk}\}$。

### 显式统计假设（Assumptions A1–A3）

- **Assumption A1（局部无偏或同偏置抵消）**：存在常数或近常数有限样本偏置偏移，使得三元组差值误差近似零均值：
  $$
  \mu_{ijk}(M) := \mathbb{E}[\epsilon_{ijk}] = b_M(i, j) - b_M(i, k) \approx 0.
  $$
  *说明*：由 Phase B 实证可知，单对 $W_1$ 与 Debiased Sinkhorn 具有显著**正向有限样本偏置**（例如 $M=64$ 时约 `+0.21`–`+0.31`），但同工况下相邻分布对 $(i,j)$ 与 $(i,k)$ 共享相同的维度 $TD=120$ 与样本量 $M$，其大部分系统正偏置在作差 $b_M(i,j) - b_M(i,k)$ 时相互抵消，剩余偏置记为 $\mu_{ijk}(M)$。若 $\mu_{ijk}(M) \neq 0$，有效间隔需修正为 $\tilde{\Delta}_{ijk}(M) := \Delta_{ijk} - \mu_{ijk}(M)$。
- **Assumption A2（Sub-Gaussian 浓度假设）**：中心化误差 $\tilde{\epsilon}_{ijk} := \epsilon_{ijk} - \mu_{ijk}(M)$ 满足方差代理为 $v_{ijk}(M) > 0$ 的 Sub-Gaussian 尾条件：
  $$
  \forall \lambda > 0, \qquad \mathbb{E}\big[\exp(\lambda \tilde{\epsilon}_{ijk})\big] \le \exp\!\left(\frac{\lambda^2 v_{ijk}(M)}{2}\right).
  $$
  *推导来源*：对于有界支撑（直径 $L$）或满足 $T_1$ 传输不等式（如次高斯尾分布）的轨迹分布，由 Kantorovich–Rubinstein 对偶与 McDiarmid 有界差分不等式，经验 1-Wasserstein 距离 $\hat{W}_1^{(M)}$ 关于其期望的涨落满足 $O(M^{-1})$ 方差代理的 Sub-Gaussian 浓度，从而线性组合 $\tilde{\epsilon}_{ijk}$ 亦为 Sub-Gaussian，且在同方差量级下 $v_{ijk}(M) = O(1/M)$。
- **Assumption A3（有效正间隔）**：$\tilde{\Delta}_{ijk}(M) = \Delta_{ijk} - \mu_{ijk}(M) > 0$。

### Proposition 3（Sub-Gaussian 排序错误概率尾界 — **依赖 A1–A3**）

在假设 A1–A3 下，由 Chernoff 界可得：

$$
P\big(\hat{d}_{H,M}(i,j) > \hat{d}_{H,M}(i,k)\big)
= P(\epsilon_{ijk} > \Delta_{ijk})
= P\big(\tilde{\epsilon}_{ijk} > \tilde{\Delta}_{ijk}(M)\big)
\le \exp\!\left(-\frac{\tilde{\Delta}_{ijk}(M)^2}{2\, v_{ijk}(M)}\right).
$$

在 A1（$\mu_{ijk}(M) = 0$）精确成立时，简化为：

$$
P(\epsilon_{ijk} > \Delta_{ijk}) \le \exp\!\left(-\frac{\Delta_{ijk}^2}{2\, v_{ijk}(M)}\right).
$$

**证明**：对任意 $\lambda > 0$，由 Markov 不等式与 Assumption A2：
$$
P(\tilde{\epsilon}_{ijk} > t) \le e^{-\lambda t}\,\mathbb{E}[e^{\lambda \tilde{\epsilon}_{ijk}}] \le \exp\!\left(-\lambda t + \frac{\lambda^2 v_{ijk}(M)}{2}\right).
$$
取最优 $\lambda^\star = t / v_{ijk}(M) > 0$（由 A3 保证 $t = \tilde{\Delta}_{ijk}(M) > 0$），代入即得 $\exp(-t^2 / (2 v_{ijk}(M)))$。$\square$

---

## 4. 适用边界与失效条件（Honest Applicability Audit）

上述 Sub-Gaussian 尾界**并非无条件普遍成立**，其关键适用边界包括：

1. **高斯 / 轻尾 / 有界分布（适用良好）**：`gaussian_var`、`gaussian_coupling` 等线性高斯机制满足 $T_1$ 传输不等式与 Sub-Gaussian 尾条件，且同工况差值偏置高度抵消，尾界具有良好指导意义。
2. **重尾分布（Sub-Gaussian 假设失效）**：如 `student_t_var`（$\nu = 3$），其高阶矩不存在，不满足 Sub-Gaussian 浓度条件，极端轨迹离群点会显著放大最优传输匹配误差与方差。Phase B 实证直接印证了这一点：在 `student_t_var` ($M=64$) 下，Exact $W_1$ 与 Debiased Sinkhorn 的 Spearman 仅 `0.57–0.59`（排序翻转率近 `0.29`），显著落后于对离群点更稳健的 Energy / RBF-MMD (`0.90`)。
3. **跨对相关性与有效样本量**：对于共用同一锚点 $i$ 的两个距离 $\hat{d}_{H,M}(i,j)$ 与 $\hat{d}_{H,M}(i,k)$，其采样噪声并非独立，方差代理 $v_{ijk}(M) = \operatorname{Var}(\epsilon_{ijk}) = \operatorname{Var}(\hat{d}_{ij}) + \operatorname{Var}(\hat{d}_{ik}) - 2\operatorname{Cov}(\hat{d}_{ij}, \hat{d}_{ik})$ 实际因共用 $i$ 样本云的正协方差而部分减小。
4. **为什么 Selective Within-Condition Ranking (`M5`) 必要**：在同工况内部（$C_i=C_j=C_k$），真实分布间隔 $\Delta_{ijk}$ 远小于跨工况间隔（Phase D 实测均值仅 $\bar{\Delta} \approx 0.027$–$0.028$），导致大量近邻三元组落入 $\Delta_{ijk}^2 / (2 v_{ijk}(M)) \ll 1$ 的高翻转噪声区。未过滤的硬同工况排序 (`M2_within_hard`) 会直接被约 14%–16% 的翻转标签误导，而 `M5_selective_within` 通过多重复一致率 $q_{ijk}$ 过滤低信噪比三元组（$\max(q_{ijk}, 1-q_{ijk}) \ge \tau$），直接切除了尾界接近 1 的高噪声区域。

---

## 5. 经验尾界核验（Phase D, $M=64, R=40$ 同工况三元组）

利用 Phase D 的 $R=40$ 独立重复同工况距离矩阵（`reports/v2_2_1/phase_d/ranking_tail_empirical_check.csv`），在每类机制随机抽取 $3{,}008$ 个有效同工况三元组，以 $R=40$ 均值作为局部参考距离并估计每组三元组的经验方差代理 $\hat{v}_{ijk}$：

| Mechanism | $M$ | $R$ | Within-C Triplets | Mean Margin $\bar{\Delta}_{ijk}$ | Empirical Flip Rate | Mean Sub-Gaussian Proxy Bound | Fraction Satisfying $\hat{P}_{\text{flip}} \le \exp(-\Delta^2/(2\hat{v}))$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | 64 | 40 | 3,008 | 0.0268 | 0.1577 | 0.4384 | **99.90%** |
| `gaussian_coupling` | 64 | 40 | 3,008 | 0.0280 | 0.1402 | 0.4158 | **99.90%** |

> **诚实说明**：表中 `Mean Sub-Gaussian Proxy Bound`（约 0.42–0.44）与实际翻转率（0.14–0.16）之间存在常数级松弛（这符合 Chernoff 指数界相对高斯尾部 $\Phi(-\Delta/\sqrt{v})$ 偏保守的典型特征），同时 99.90% 的三元组满足该代理上界，说明在高斯机制下 Proposition 3 提供了可靠的方向性保守上界。

---

## 6. 三类陈述严格分类汇总（Epistemic Classification）

| 类别 | 具体内容 | 本项目验证方式 |
|---|---|---|
| **(A) 严格证明的确定性命题** | Proposition 1（逐对三项三角分解）；Proposition 2（$W_1$ 历史截断误差传递界）；事件等价性 $\{\hat{d}_{ij}>\hat{d}_{ik}\} \Leftrightarrow \{\epsilon_{ijk}>\Delta_{ijk}\}$ | 解析证明 + `test_07` 数值零违背验证 |
| **(B) 依赖显式假设的概率界** | Proposition 3（Sub-Gaussian 排序错误尾界，显式依赖 A1–A3）；有限 $N$ 统计学习超额风险分解 | Chernoff 推导 + 显式标注 A1（偏置抵消）、A2（Sub-Gaussian 尾）、重尾失效边界 |
| **(C) 经验观察与机制解释** | 同工况平均间隔极小（$\bar\Delta \approx 0.027$）导致 $M=64$ 翻转率达 14%–16%；重尾 Student-$t$ 下 OT 排序退化；$N$ 为 $N=128$ 阶段主瓶颈；`M5` 选择性过滤在 10-Seed 确认实验中显著优于未过滤 `M2` | Phase B / C / D 原始 CSV 与统计检验结果 |
