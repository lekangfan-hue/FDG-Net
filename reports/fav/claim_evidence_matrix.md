# 主张、证据与允许表述

差值为准确率百分点，除注明外给出 95% 配对区间和族内 Holm p。P1、P2 使用旧证据，不将它们计为新验证。数学恒等式不适用显著性检验。下表将 P5 的学习价值与更强的独立算法优势合并评为部分支持。

| 主张 | 判定 | 理论、实现及实验 | 反例、条件与允许表述 |
|---|---|---|---|
| P1 有限样本估计不确定性 | SUPPORTED | [嵌套方差](../V2.3.2_R1/04_SYNTHETIC_VARIANCE_VALIDATION.md) 分解历史与未来。独立模拟历史 1.49979、未来 0.79924，按原 MCSE 的正态近似 95% 区间 [1.4942,1.5054]、[0.7979,0.8006]。原验证用 5 MCSE，无 p 值 | 相关历史使历史分量偏移。只在独立块条件下解释分解 |
| P2 排序可靠性 | SUPPORTED | [方向均值与 Cantelli 界](../fsv/methods.md) 同时含间隔、偏差、方差。[FSV 风险](../../results/fsv/statistics/risk.csv) 原生风险 AUROC 对 .5 为 −.0563 [−.0740,−.0381]，p=4.58e−6 | 方向均值非正时不能用该界。不能由方差单独推断错误概率 |
| P3 原生尺度敏感 | SUPPORTED | [原生中位数反例](theoretical_properties.md)，[图 3 数据](../../results/fav/scale_statistics.csv) B/S2 −2.893 [−3.193,−2.588]，p=1.12e−8 | 统一尺度抵消，S3 反而有益。异质尺度能改变收益 |
| P4 SIHG 不变量 | SUPPORTED | [证明](theoretical_properties.md) 与 [图 2 数据](../../results/fav/invariants.csv)。解析差 0，双精度梯度差≤8.33e−17。CI 和 p 不适用 | 仅限正面板缩放、固定历史与批次。任意输入变换无保证 |
| P5 SIHG 学习及稳健性 | PARTIALLY_SUPPORTED | [两级平均](../../experiments/fav/method.py)，[图 3](E1_core_learning_report.md) G−A +1.836 [1.572,2.108]，p=1.30e−8。G−E +0.142 [−0.041,0.336]，p=.166 | G−F 非劣下界 −0.606。可称相对等权有效且监督尺度稳健，不能宣称独立优于简单权重 |
| P6 统计结构 | SUPPORTED | [同参数对照](E2_encoder_report.md)，图 5，I−J +6.598 [6.126,7.093]，I−G +6.549 [6.076,7.020]，均 p=1.30e−8 | K−G 为负，单独统计特征不能普遍替代原骨干。融合的结构贡献成立 |
| P7 模块条件贡献 | SUPPORTED | [图 4 消融](../../results/fav/factorial_results.csv) 固定 SSGE，I−H +2.329 [2.065,2.582]，p=1.30e−8。固定 SIHG 见 P6 | 交互 +0.493 [0.202,0.789]，p=.0144，21/30。支持两个条件贡献，不主张强协同或处处有益 |
| P8 多种预算有效 | SUPPORTED | [图 6 四角对照](../../results/fav/budget_statistics.csv) 固定 B、C，最小 I−A 在 128/8，+7.031 [6.487,7.552]，p=4.28e−8 | [图 7](../../results/fav/margin_statistics.csv) 不稳定参考 I−A +1.021 [−0.312,2.419]，p=.315。限五个预算，不推断单调性 |
| P9 跨机制泛化 | SUPPORTED | [图 8 源域重估](../../results/fav/transfer_statistics.csv) I−A 宏均 +8.191 [7.782,8.597]，p=5.22e−8，最差 +1.553 [0.982,2.158]，p=.000107 | 五折相对 A 均通过。GMM 近随机且 I−H 负向，仅支持指定留一任务 |
| P10 真实下游有效 | NOT_SUPPORTED | [图 9 时间配对](../../results/fav/downstream_statistics.csv) 校正 ES 以 A−I 计。Weather 头 −.322 [−.475,−.181]，p=.0078 | Weather 检索 +.113 [.034,.212]，p=.266。没有跨数据集稳定改善 |

[主表](../../results/fav/primary_statistics.csv)给出逐项 dz、精确 p、Holm p 和方向计数。[图表与底层数据映射](REPRODUCE.md)列出脚本、工件位置与审计范围。
