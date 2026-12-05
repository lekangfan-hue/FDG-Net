# MC-POS 理论分析

以下是已有统计工具对本方法的推论。固定一个三元组及训练侧轨迹变换，记 \(Z=\Psi(Y)\)，\(D\) 为平方根 Energy Distance，\(\Delta=D_{ik}-D_{ij}\)。除特别说明，抽样结论条件于锚点及其后验分布。

## 1. MC 抽样、距离误差与有限 M 方向

记 \(\pi_M^+=\Pr(\hat\Delta_M>0)\)、\(\pi_M^0=\Pr(\hat\Delta_M=0)\)。MC-POS 使用的概率对象为 \(\pi_M=\pi_M^++\pi_M^0/2\)。总体排序 \(y^\star=\mathbf1[\Delta>0]\)，理论方向比较排除总体平票 \(\Delta=0\)。在 \(\Delta>0\) 时，单次方向出错（平票作半错）为 \(1-\pi_M\leq\Pr(\hat\Delta_M\leq0)\)。

欧氏 ground distance 为负型。取距离核特征 \(\phi\)，有 \(\|\phi(Z)-\phi(Z')\|_{\mathcal H}^2=\|Z-Z'\|_2\)，且 \(D(P,Q)=\sqrt2\|\mu_P-\mu_Q\|_{\mathcal H}\)。这个式子代入经验均值嵌入正好给出本项目的等权 V-statistic 平方根。选距离核基点为 0 时，有限 \(\mathbb E\|Z\|\) 足以使 \(\sigma_s^2=\mathbb E\|\phi(Z_s)-\mu_s\|^2<\infty\)。[Sejdinovic 等](https://doi.org/10.1214/13-AOS1140) · [Székely 与 Rizzo](https://pages.stat.wisc.edu/~wahba/stat860/pdf4/Energy/JSPI5102.pdf)

各云内独立采样，重复内两距离共用锚点云。令 \(E_s=\|\hat\mu_s-\mu_s\|\)，则 \(\mathbb E E_s^2=\sigma_s^2/M\)。逆三角不等式给出

\[
|\hat\Delta_M-\Delta|\leq\sqrt 2(2E_i+E_j+E_k),\quad
\mathbb E|\hat\Delta_M-\Delta|^2\leq \frac{K}{M},\qquad
K=8(2\sigma_i^2+\sigma_j^2+\sigma_k^2).
\]

第二步使用带权 Cauchy–Schwarz。于是 \(\Delta>0\) 时，\(\Pr(\hat\Delta_M\le0)\leq\min(1,K/(M\Delta^2))\)。它同时包含了平方根变换的偏差与随机波动。对于存在有限一阶矩的 Student-t 轨迹，该论证有效。此处没有对重尾距离或间隔假设 sub-Gaussian 尾。

另有有界支持特例。若 \(\|Z\|\leq L\)，替换一条锚点观测可使间隔至多改变 \(4\sqrt L/M\)，替换任一邻居观测至多改变 \(2\sqrt L/M\)。三个云的 \(3M\) 条轨迹独立，故平方敏感度和至多 \(24L/M\)。又 \(\mathbb E\hat\Delta_M\geq\Delta-\sqrt{K/M}\)，所以有界差分给出

\[
\Pr(\hat\Delta_M\leq0)\leq
\exp\left[-\frac{M(\Delta-\sqrt{K/M})_+^2}{12L}\right].
\]

这些界给出依赖 \(M\) 和间隔的上界。它们不能推导每个三元组的真实排序概率随 \(M\) 单调改善。

## 2. 有限 R 下估计的是同 M 的排序概率

独立重复的 \(S_r\in\{0,0.5,1\}\) 同均值 \(\pi_M\)。Hoeffding 不等式直接给出

\[
\Pr(|\hat p_{M,R}-\pi_M|>\epsilon)\le 2 e^{-2R\epsilon^2}.
\]

在没有平票质量时 \(\pi_M=\pi_M^+\)。一般情形下，对 \(\pi_M^+\) 的保证多一个确定偏移 \(\pi_M^0/2\)。同一重复内两条距离的依赖已包含在 \(S_r\) 的分布里。共享锚点的不同三元组也可依赖，单个公式并未声称跨三元组独立。[Hoeffding](https://doi.org/10.1080/01621459.1963.10500830)

以总体方向 \(y^\star\) 为目标时，
\[
\mathbb E(\hat p_{M,R}-y^\star)^2=(\pi_M-y^\star)^2+\operatorname{Var}(S_r)/R.
\]

固定 \(M\) 后，独立重复降低方差项。固定 \(B\) 时，\(M=B/R\) 同时影响偏差与方差分子。因此最佳分配依赖分布机制、间隔分布及评价目标。E2 式的有限重复参考仍有估计误差，和双 4096 轨迹的高预算方向参考是两个不同对象。

## 3. 软监督的目标误差和覆盖

对 logit \(a_\theta=(d^z_{ik}-d^z_{ij})/\tau\)，BCE 为 \(\ell(p,a)=\log(1+e^a)-pa\)。从而

\[
\ell(\hat p,a_\theta)-\ell(\pi_M,a_\theta)=-(\hat p-\pi_M)a_\theta.
\]

DGCE 的 L2 归一化使 \(|a_\theta|\le 2/\tau\)。对于给定三元组，绝对估计偏差以至少 \(1-\delta\) 的概率不大于 \((2/\tau)\sqrt{\log(2/\delta)/(2R)}\)，其期望绝对值不大于 \(1/(\tau\sqrt R)\)。固定未经此流选取的 \(\theta\)，有限 R 的点态 BCE 差在 MC 平均下为零。训练后选出的 \(\theta\) 可能与噪声相关，不能把点态无偏直接用作其泛化结论。对有限 \(N_t\) 个预定三元组可用并集界，但其 \(\log N_t\) 并不增加有效独立样本数。

若改用 \(y^\star\)，误差还含 \((2/\tau)|\pi_M-y^\star|\)。在无权重 MC-POS 中，所有抽到的三元组进入平均。尤其在 \(\hat p=0.5\) 时，导数为 \(\sigma(a_\theta)-0.5\)，会将非零 logit 向零拉近。此机制并不等于告知某个确定近邻。可靠性加权使有效总质量变小会改变所评估的风险。以全覆盖风险比较时仍需计入被丢弃或降权区域。

## 4. 共享锚点下的经验风险与泛化

设有 \(G\) 个独立同分布的工况组 \(W_g\)，每组可包含任意相关或重叠窗口、共享锚点和 MC 标签。同组全部或预先规定抽样的三元组的 BCE 平均记为 \(L_f(W_g)\)。函数类 \(\mathcal F\) 为输出范数至多 1 的可测 DGCE 编码函数族，先导选定的温度固定。令 \(L_{\max}=\log(1+e^{2/\tau})\)。整个组是一个随机单元，且 \(0\le L_f(W)\le L_{\max}\)。如预处理用本批训练组拟合，需固定一个独立拟合变换或把所有允许的变换、伪标签计算及选取参数并入函数类，使用扩大类的复杂度。

对总体软标签风险 \(R(f)=\mathbb E_W L_f(W)\) 和经验风险 \(\hat R_G(f)\)，ghost sample 对称化后对两侧上确界应用有界差分，每替换一个组只改变 \(L_{\max}/G\)。以下采用标准 Rademacher 风险界方法。以至少 \(1-\eta\) 的概率有下式。[Bartlett 与 Mendelson](https://www.jmlr.org/papers/v3/bartlett02a.html)

\[
\sup_f|R(f)-\hat R_G(f)|
\le 2\mathfrak R_G(\{L_f:f\in\mathcal F\})
+ L_{\max}\sqrt{\frac{\log(2/\eta)}{2G}}.
\]

这里 \(\mathfrak R_G=\mathbb E_{W,\sigma}\sup_f G^{-1}\sum_g\sigma_g L_f(W_g)\)，有效独立单位为 \(G\)。若实际优化联合描述符损失，将其附加项另行纳入有界函数类，或再控制其对排序近似极小化的影响。此式未对当前 Transformer 权重范数或跨组依赖数据给出数值复杂度。跨组窗口重叠时需从相互独立的序列取组，或另给隔离块及可验证的混合界。单组长序列不能直接套用 \(G\) 独立组结论。

## 5. 排序代理风险与检索遗憾

对于固定查询和候选库，若用于检索的距离可在该库上同尺度近似 \(D\)，且 \(\sup_j|\tilde D_j-D_j|\leq\varepsilon\)，选择 \(\tilde D\) 的前 K 项所产生的平均 \(D\) 遗憾至多 \(2\varepsilon\)。证明是为所选集合和最优集合各加一次 \(\varepsilon\)，中间利用前 K 的经验最优性。组内排序 BCE 不提供这一跨集合一致近似。高相关也可由远距离对贡献，而检索只在最邻近候选处竞争。训练库只有有限独立未来观测时，预测分布构建与概率评分还涉及库覆盖和噪声。论文中应以独立检索诊断评估这些差异。
