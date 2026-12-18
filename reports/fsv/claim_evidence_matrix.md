# FDG-Net 论文主张与可核验证据

以[主协议](protocol.md)、[冻结参数](../../experiments/fsv/plan.yaml)和[数学推导](methods.md)为共同前提。M8 为冻结候选，M2 为 U-Hard。除真实数据外，全部新检验按 30 次独立数据重复配对，先合并模型种子。表中 p 均为各检验族的 Holm 校正值。原始 p、标准差、配对效应量和正向次数在对应统计表。pp 表示百分点。未通过支持条件的主张也列在表中。

| 可检验主张和判定 | 理论依据与实现 | 实验、结果和统计 | 适用条件和限制 |
|---|---|---|---|
| 历史收益可复算，支持 | 排名由嵌入点对距离差的符号决定。[复算](../../experiments/fsv/history.py) | [阶段 0](evidence_inventory.md)和[原始归档复核](../../results/fsv/manifests/historical_recheck.csv)两轮 +1.454、+1.432 pp | 旧重复只作背景，不能增加本轮样本量 |
| U 修正消除拟合律下的对角偏差，支持 | 给定历史拟合，用 R(R−1) 个非对角项估计组内期望，锚点共用。块均值样本方差除以 B。[教师实现](../../experiments/fsv/teacher.py) | FSV-1 的[单元测试](../../results/fsv/manifests/complete_tests.log)与[参考误差](../../results/fsv/aggregated/oracle_checks.csv)，4350 面板通过 | 条件无偏的代数结论无须 p 值。历史估计偏差、模拟近似和取符号误差仍在 |
| 低权重指示三元组错序，反向证据 | Cantelli 上界还含方向均值，方差不能单独给出错误概率。[风险计算](../../experiments/fsv/risk.py) | [FSV-1](fsv1_risk_report.md)及[风险检验](../../results/fsv/statistics/risk.csv)，整体 .444、机制内 .363、锚点内 .363，p 均小于 .00001 | 仅 2190 个锚点两类俱全。机制均值之间的相关性只作探索 |
| 加权可改善独立参考排序，支持 | 共享 U 方向和归一化排序损失，仅改变训练权重。[训练](../../experiments/fsv/train.py) | [FSV-2](fsv2_geometry_report.md)的[五项比较](../../results/fsv/statistics/geometry.csv)均过 0.5 pp，M8−M2 +1.582 [1.401,1.778] pp，30/30，p=9.31e−9 | M=R=32，L=8。仅涵盖指定编码器、统计对照和排序适配 |
| 跨机制普遍提升，不支持 | 总体差为五种机制差值等权平均，正均值不要求每项为正。[评价](../../experiments/fsv/evaluate.py) | FSV-2 [分机制](../../results/fsv/statistics/geometry_by_mechanism.csv)，Student-t +3.852 pp，混合和切换机制对 M2 均 p=1 | 最差机制接近随机，见[完整指标](../../results/fsv/aggregated/main.csv) |
| 用理想教师度量可恢复差距，不适用 | 分母须有稳定正下界，共享网络最优值没有由标签正确性直接给定的顺序 | FSV-2 [M9−M2](../../results/fsv/statistics/ideal.csv) −0.140 pp，p=.0131 | 仅理想监督参照，排除部署比较和缩减百分比 |
| 直接纠正教师错误，不支持 | 净差等于错误率乘 NCR 减正确率乘 NDR。[逐项分解](../../experiments/fsv/metrics.py) | [FSV-3](fsv3_noise_report.md)和[分割计数](../../results/fsv/aggregated/correction.csv)，M8 测试净差 −26.44 pp，核验残差 ≤2.23e−16 | 描述性恒等式。教师额外使用辅助样本，网络只见历史和工况 |
| 跨重采样稳定性同步提高，不支持 | 固定目标、初值和排程，仅变化有限估计流，要求精度与两项稳定性共同改善 | FSV-3 [三世界检验](../../results/fsv/statistics/noise.csv)，精度 +1.585 pp，稳定性两项 p≈.923，见[坍塌指标](../../results/fsv/aggregated/consistency_summary.csv) | 三对世界共享同一重复，未检出差异不构成等效性结论 |
| 机制间权重分配是主要贡献，支持 | 分解批内总权重和组内相对权重，D 保持原损失。[正交实现](../../experiments/fsv/train.py) | [FSV-4](fsv4_mechanism_report.md)和[五个对比](../../results/fsv/statistics/factorial.csv)，B−A +1.780、D−C +1.401 pp，均 p=9.31e−9 | 仅平衡批次内作归因，初始梯度与 [ESS](../../results/fsv/aggregated/weights.csv) 不能排除优化路径差异 |
| 机制内信息有独立增量，证据不足 | C−A 与 D−B 应同时改善，条件置乱还须支持原始对应关系 | FSV-4 [交互检验](../../results/fsv/statistics/factorial.csv)，C−A +.372 pp，D−B −.006 pp，p=.937。历史锚点差 p=.05109，[置乱守恒](../../results/fsv/aggregated/legacy_shuffles.csv) | 组内单独使用有小幅改善，交互为负。不能称组内效果恒为零 |
| 同一项的加权正确信号增强，未证实 | WSS 为正误权重质量差除以总质量，等权为 1−2p。[固定项计算](../../experiments/fsv/evaluate.py) | FSV-4 [D−A](../../results/fsv/statistics/signal.csv) +.000028，p=1，[分层值](../../results/fsv/aggregated/wss_summary.csv) | 每项仅三次观测，无法由局部信号推出全局最优几何 |
| 九个预算格的平均增益，支持 | 固定 L，分离历史拟合 M 与每云 R。[预算实现](../../experiments/fsv/grid.py) | [FSV-5](fsv5_boundary_report.md)和[九项检验](../../results/fsv/statistics/grid.csv)，+.700 至 +2.281 pp，每格 28–30 次正向，p≤3.17e−8 | [预算与共享流](boundary_protocol.md)只覆盖 3×3，不能外推单调规律 |
| 近零区承担大部分错序，支持 | 同一符号扰动在小间隔可翻转方向，按参考分桶。[分层计算](../../experiments/fsv/strata.py) | FSV-5 [有效分母和增益](../../results/fsv/aggregated/stratum_gains.csv)，3094/3148 次在近零组，大间隔 0 次，仍 +.526 pp | 中心配置描述统计，分层未独立检验，参考不稳定项另列 |
| 噪声越强且越可识别则越受益，不支持 | 检验中心化错率与原生风险 AUROC 的乘积。[回归](../../experiments/fsv/boundary.py) | FSV-5 [交互项](../../results/fsv/statistics/joint.csv) −.602，区间 [−.915,−.340]，p=.00060 | 同源测量，只有 144/1350 行 AUROC 超过 .5，不能作因果推断 |
| 对未见机制有平均迁移收益，支持 | 各折只从源域估计尺度与监督权重。[留一实现](../../experiments/fsv/transfer.py) | FSV-5 [跨折](../../results/fsv/statistics/transfer.csv)对 M2 +2.194 pp，30/30，p=5.59e−9。[留出混合高斯](../../results/fsv/statistics/transfer_by_mechanism.csv) p=.116 | 训练覆盖四种机制，折内比较，不能推断任意域外迁移 |
| 全面改善真实概率预测，不支持 | 校正 Energy Score 在样本项中去对角，测试只用既往已观测信息。[时序数据](../../experiments/fsv/forecast_data.py)与[评分](../../experiments/fsv/forecast_eval.py) | [FSV-6](fsv6_downstream_report.md)和[时间块推断](../../results/fsv/statistics/forecast.csv)，Electricity 对 M2 两项 p=1，Weather 冻结头变差 p=.0032，Traffic 两项改善 p=.0016、.0265 | [四通道预案](real_protocol.md)，3 数据集各一次时间划分。块自举依赖弱相关。近邻并非独立同分布，校正不保证无偏 |
| 实验可追溯，已核验 | 从嵌入和参考独立重算统计量，验证数据隔离和检查点。[核验代码](../../experiments/fsv/check_grid.py) | [核心](../../results/fsv/manifests/core_audit.json)、[扩展](../../results/fsv/aggregated/integer_confirmation.csv)、[时间边界](../../results/fsv/aggregated/forecast_audit.csv)、[完整索引](../../results/fsv/manifests/artifacts.csv) | 计算一致性检查不作显著性检验。大型原始工件按[复现指南](REPRODUCE.md)在实验机保留 |

**论文决策**为 B 与 D。可以主张有限样本环境下的混合机制排序收益及其主要归因。不支持以三元组校准、直接纠错、普遍抗噪或全面提升真实任务作为主张。已有方法适配和反例见[总报告](final_scientific_report.md)。
