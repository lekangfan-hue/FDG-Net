# UCOGL 方法消融

所有比较在相同编码器、训练/验证/测试划分和 $B=640$ 下完成。图 4 和下表在数据种子内配对，差值为第一个方法减第二个方法。

| 受控因素 | 配对差值 | 95% CI | 数据种子级 $d_z$ | Holm $p$（配对 $t$） | Holm $p$（符号翻转） |
|---|---:|---:|---:|---:|---:|
| Soft labels from the same repeats | +0.0170 | [+0.0031, +0.0324] | +2.16 | 0.0680 | 0.5000 |
| BCE versus hinge on pooled labels | +0.0245 | [+0.0007, +0.0476] | +1.52 | 0.1906 | 0.5000 |
| Soft labels with identical lower-bound weights | -0.0026 | [-0.0129, +0.0088] | -0.26 | 1.0000 | 1.0000 |
| Lower-bound continuous weighting | -0.0105 | [-0.0334, +0.0120] | -0.46 | 1.0000 | 1.0000 |
| Empirical continuous weighting | -0.0120 | [-0.0234, -0.0013] | -1.15 | 0.3683 | 0.5000 |
| Lower-bound versus empirical weights | +0.0015 | [-0.0203, +0.0220] | +0.08 | 1.0000 | 1.0000 |
| Threshold versus continuous weights from q-hat | -0.0043 | [-0.0138, +0.0049] | -0.92 | 0.5476 | 0.6250 |
| Pooling versus mean-of-distances | +0.0022 | [-0.0043, +0.0095] | +0.57 | 1.0000 | 1.0000 |

软标签对照使用同一份重复样本，硬化多数标签时保留 0.5 的平票。A3 和 UCOGL 共用由 $q^L$ 产生的权重。A4 和 A5 都直接使用经验 $\hat q$，分别实施连续加权和阈值筛选。UCOGL 与 A4 的比较考察 Hoeffding 下界引入的权重变化，包括它对覆盖率和权重总量的影响。Pooled 与 Ensemble 在同一批轨迹下计算。

早期的相同预算比较使用按权重和归一化及首批损失缩放，且硬与软标签采用不同点估计来源。分区种子复跑改用固定乘数、固定三元组分母和同源硬标签对照。旧数据用于研究审计。

[按机制的配对差值](statistics/e3_ablation_paired.csv) · [方法指标和权重统计](statistics/e3_means.csv) · [图 4](figures/figure_04_ablation.pdf)
