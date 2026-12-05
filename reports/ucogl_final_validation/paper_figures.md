# 论文图表与复现

运行 `python -m experiments.ucogl_final_validation.summarize_final_validation` 从现有 CSV 生成 PDF、PNG、统计表和结果报告。原始清单列出每组实验的样本和随机种子。绘图脚本通过共享函数读取数据，图中文字和曲线无需手工编辑。

## 运行入口

在仓库根目录使用项目 Python 环境执行下列模块。按 Manifest 给出的种子和配置重试时，按机制或数据种子完成的训练与打分产物可复用。

| 试验 | 入口与参数 |
|---|---|
| E1 | `run_e1_oracle --output-dir reports/ucogl_final_validation/e1_reproduction` |
| E2 | `run_e2_independent_check` |
| E3 | `run_e3_orthogonal --study e3_partitioned`，然后 `check_e3_test_reference gaussian_var gaussian_coupling student_t_var garch` |
| E3 固定轮数 | `run_e3_orthogonal --study e3_fixed_epochs`，然后在同样的参考检查入口加 `--study e3_fixed_epochs` |
| E4 | `run_e4_fixed_A`，另对两个 Gaussian 机制各运行 `run_e4_independent_sweeps <mechanism>` |
| E5 | `run_e5_retrieval --study e5_partitioned --task-mode <mode>`，分别运行 condition_aware 和 history_only |

模块路径前缀为 `experiments.ucogl_final_validation.`。原始训练逐三元组的概率、可靠性下界和权重保存在 UCOGL 对应运行目录的 `triplet_reliability.npz` 中。高预算双流参考、检索邻居和权重数组的存储位置由各运行 Manifest 索引。

| 图 | 图注草稿 | 数据来源 |
|---|---|---|
| [1](figures/figure_01_method.pdf) | 条件轨迹经时序差分映射后分别进入池化距离估计与独立重复的排序监督。图中数值取自 Gaussian VAR 的一个实际三元组。 | E2 独立重复原始 CSV |
| [2](figures/figure_02_distance_reliability.pdf) | 固定总预算下的距离偏差、配对排序错误，以及分箱的独立重复一致性和参考方向一致性。 | E2 预算与独立重复原始 CSV |
| [3](figures/figure_03_geometry.pdf) | 四机制内的几何保持能力。点为数据种子等权均值，区间为两阶段自举，纵轴按机制显示观测范围。 | E3 通过门槛的高预算参考复评分 |
| [4](figures/figure_04_ablation.pdf) | 固定 MC 预算的关键因素消融。点为配对差值，线为 95% 自举区间。 | E3 复评分的配对检验 |
| [5](figures/figure_05_generalization.pdf) | 改变组数、锚点数、历史长度、单批样本量和重复数对模型的影响。固定 H 的对照复用评估面板。阴影表示按数据种子重采样的区间。 | E4 固定锚点与独立配对实验 |
| [6](figures/figure_06_retrieval.pdf) | 两种任务在 K=10 下的经验参考检索遗憾与独立观测 Energy Score。不同终点各自用原始单位。 | E5 分区随机流复验原始 CSV |
| [7](figures/figure_07_margin_error.pdf) | 独立评估流中，平均排序间隔的错误率随校准信噪比变化。虚线和点线由校准流的样本均值、方差代入两种参考形状。 | E2 独立重复原始 CSV |
| [E1 补图](figures/supplement_e1_oracle_convergence.pdf) | 两种任务的参考距离独立流一致性。虚线为事先规定的 Spearman 和相对误差阈值。 | E1 参考收敛 CSV |
