# Proposition 3 两层方差与平衡设计下的无偏估计

以下所有期望、方差和协方差都在给定固定面板、固定三元组及固定 \(M,R\) 下计算。令 \(H_b\) 包含历史重复 \(b\) 在所有上下文的历史样本。将一次未来云在所有上下文的轨迹记为 \(F_{bc}\)，并令 \(G_{bc}=G(H_b,F_{bc})\)。设 \(G\in L^2\)。Energy 的平方 V 与平方 U 由有限个两两欧氏范数线性组合而成，轨迹的二阶矩足以保证其间隔具有二阶矩。五种机制的矩条件见冻结版的记录。[V2.3.2 矩条件](../../outputs/V2.3.2/moment_assumptions.json)

## 总体全方差分解

定义 \(\mu(H)=\mathbb E[G\mid H]\)，\(\sigma^2(H)=\operatorname{Var}(G\mid H)\)。将 \(G-\mathbb EG\) 写成 \(G-\mu(H)+\mu(H)-\mathbb EG\)。交叉项的期望为零，因为 \(\mathbb E[G-\mu(H)\mid H]=0\)。因此

\[
 V_{\mathrm{total}}=\operatorname{Var}(G)
 =\underbrace{\operatorname{Var}_H(\mu(H))}_{V_H}
 +\underbrace{\mathbb E_H[\sigma^2(H)]}_{V_F}.
\]

这个总体恒等式只需要二阶可积。在旧全局 EM 中也可对全部历史 \(\mathcal H=(H_1,\dots,H_B)\) 条件化，得到单个位置的全方差分解。

## 独立重复时的无偏性

取 \(B,C\ge 2\)，假设 \(H_b\) iid。给定全部历史，未来云在每组内 iid，各组之间条件独立，第 \(b\) 组的条件分布只取决于 \(H_b\)。定义

\[
 \bar G_b=\frac1C\sum_{c=1}^{C}G_{bc},\quad
 s_b^2=\frac1{C-1}\sum_{c=1}^{C}(G_{bc}-\bar G_b)^2,\quad
 s_{\bar G}^2=\frac1{B-1}\sum_{b=1}^{B}(\bar G_b-\bar G)^2.
\]

\(\bar G=B^{-1}\sum_b\bar G_b\)。[代码](../../experiments/v2_3_2_theory_validation/variance_decomposition.py)按第一轴 \(b\)、第二轴 \(c\) 计算，分别用 \(C-1\) 和 \(B-1\) 为分母，对尾部各三元组逐个计算。估计量定义为

\[
 \widehat V_F=\frac1B\sum_b s_b^2,\qquad
 \widehat V_H=s_{\bar G}^2-\frac{\widehat V_F}{C},\qquad
 \widehat V_{\mathrm{total}}=\widehat V_H+\widehat V_F.
\]

对给定 \(H_b\) 的 iid 云应用样本方差恒等式。将 \(\sum_c(G_{bc}-\bar G_b)^2\) 写成 \(\sum_c(G_{bc}-\mu(H_b))^2-C(\bar G_b-\mu(H_b))^2\)，其条件期望是 \(C\sigma^2(H_b)-\sigma^2(H_b)\)。因此

\[
 \mathbb E[s_b^2\mid H_b]=\sigma^2(H_b),\quad
 \mathbb E[\bar G_b\mid H_b]=\mu(H_b),\quad
 \operatorname{Var}(\bar G_b\mid H_b)=\frac{\sigma^2(H_b)}{C}.
\]

取期望得 \(\mathbb E[\widehat V_F]=V_F\)。历史的 iid 性与各组未来云的条件独立性使 \(\bar G_b\) iid。对其应用相同的样本方差恒等式和全方差公式可得

\[
 \mathbb E[s_{\bar G}^2]=\operatorname{Var}(\bar G_b)=V_H+\frac{V_F}{C},\qquad
 \boxed{\mathbb E[\widehat V_H]=V_H},\qquad
 \mathbb E[\widehat V_{\mathrm{total}}]=V_H+V_F.
\]

对历史项而言，共同边缘均值和方差加上组间零协方差已足以得到同一个期望。历史 iid 与未来组条件独立是本实现设计采用的充分条件。

## 跨历史协方差与非交换情形

令 \(\mu_b=\mathbb E[G_{bc}\mid\mathcal H]\)，\(\sigma_b^2=\operatorname{Var}(G_{bc}\mid\mathcal H)\)。允许 \(\mu_b\) 依赖全部历史。若给定 \(\mathcal H\) 时各组未来云在组内 iid，且组间的未来云均值条件不相关，则

\[
 \mathbb E[\widehat V_F\mid\mathcal H]=B^{-1}\sum_b\sigma_b^2,\qquad
 \mathbb E[s_{\bar G}^2\mid\mathcal H]
 =\frac{\sum_b(\mu_b-\bar\mu)^2}{B-1}+\frac{\sum_b\sigma_b^2}{BC}.
\]

第二式可由逐对恒等式
\(s_x^2=[B(B-1)]^{-1}\sum_{b<b'}(x_b-x_{b'})^2\)
推出。每对未来误差贡献 \((\sigma_b^2+\sigma_{b'}^2)/C\)，每个下标出现在 \(B-1\) 对中。估计量减去 \(\widehat V_F/C\) 后正好消去这一项。令 \(m_b=\mathbb E\mu_b\)，\(\bar m=B^{-1}\sum_bm_b\)。对逐对恒等式取期望，得到一般式

\[
 \mathbb E[\widehat V_H]
 =\frac1B\sum_b\operatorname{Var}(\mu_b)
 -\frac{2}{B(B-1)}\sum_{b<b'}\operatorname{Cov}(\mu_b,\mu_{b'})
 +\frac1{B-1}\sum_b(m_b-\bar m)^2.
\]

同时 \(\mathbb E[\widehat V_F]=B^{-1}\sum_b\mathbb E\sigma_b^2\)。交换对称时 \(m_b\) 相同、边缘方差为 \(\tau^2\)、跨重复协方差为 \(\kappa\)。因此

\[
 \boxed{\mathbb E[\widehat V_H]=\tau^2-\kappa}.
\]

正 \(\kappa\) 使估计量相对 \(\tau^2\) 向下偏，负 \(\kappa\) 使其向上偏。若未来组的均值有条件协方差，一般式还须减去
\(\frac{2}{B(B-1)}\sum_{b<b'}\mathbb E[\operatorname{Cov}(\bar G_b,\bar G_{b'}\mid\mathcal H)]\)。
组内云相关时，\(s_b^2\) 的条件无偏性也须重新核查。

旧 EM 使任一 \(\widehat\pi_b\) 可能依赖全体历史的共同停止时间。该结构足以否定一般性的逐重复隔离，但缺少证据确定真实 \(\kappa\) 是否非零。共享停止还可能改变 \(\tau^2\) 本身，因此 \(\tau^2-\kappa\) 表示旧耦合设计的期望，单凭加入 \(\kappa\) 无法恢复新版的 \(V_H\)。R1 用同一重复内的上下文残差决定停止，包含确定性上限。达到上限的拟合也保有逐重复隔离性，此时命题适用于**带上限的拟合规则**。未来云的条件独立性来自另行审计的抽样设计。[随机流审计](01_INDEPENDENCE_AUDIT.md)

## 有限样本的负历史分量

\(V_H\) 是总体方差，\(\widehat V_H\) 是两个随机量之差。有限样本下可能 \(s_{\bar G}^2<\widehat V_F/C\)，因此保存负历史分量。截断会把所有负值向上移动，当负值以正概率出现时会引入向上偏差。总量估计仍可写成 \(s_{\bar G}^2+(1-1/C)\widehat V_F\)，理论算术下非负。

描述性方差以 \(BC\) 为分母，等于 \((B-1)s_{\bar G}^2/B+(C-1)\widehat V_F/C\)。它与修正总量相差 \(s_{\bar G}^2/B\)，该恒等式仅使用平方和分解，适用于任意组间依赖结构。冻结报告的数值恒等式检查保持有效，其关于独立重复和无偏性的解释应采用本报告列出的条件。
