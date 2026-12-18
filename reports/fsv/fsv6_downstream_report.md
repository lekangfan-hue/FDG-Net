# FSV-6　时间隔离的预测检验

**主要数据集没有显示稳定优势。** Electricity 上两种任务对 U-Hard 的差异均不确定。Weather 冻结头显著变差。Traffic 扩展两项优于 U-Hard，仍有普通监督和自监督对照表现更好。不能据此主张全面改善真实预测。

## 数据与时间边界

采用公开 [LSF 数据镜像](https://huggingface.co/datasets/dunzane/time-series-dataset/tree/main/LSF) 中的 [Electricity](https://huggingface.co/datasets/dunzane/time-series-dataset/blob/main/LSF/electricity/electricity.csv)、[Weather](https://huggingface.co/datasets/dunzane/time-series-dataset/blob/main/LSF/weather/weather.csv) 和 [Traffic](https://huggingface.co/datasets/dunzane/time-series-dataset/blob/main/LSF/traffic/traffic.csv)。来源、文件摘要、时间边界及每折训练截止点见 [real_sources.json](../../results/fsv/manifests/real_sources.json)。这是四变量、8 步输入、8 步输出子任务。电力与交通选首四列，气象为气压、气温、相对湿度和风速。测试各有 656、1316、437 个起报点。剔除重复时间、缺失和含哨兵值窗口。以第一段 30% 的均值与标准差为单位，分数只能在数据集内比较。

[预案](real_protocol.md) 固定 5 折前向教师，每折仅使用该折起点之前已完整观测的窗口。岭回归给出条件均值，块自举刻画教师拟合变化，按拟合残差整条重采样生成条件创新。仅在此残差模型假设下定义预测分布。没有将不同起报点的原始未来当作同一状态的独立样本。每套数据共享 3,686,400 条合成教师轨迹。几何组学习输入只含历史和常量工况。未接触测试目标进行参数选择。预测头的实际训练对象、残差校准段、验证、测试均时间隔离。检索仅从训练库取已完整观测的 32 条未来，校验每个邻居标签的时间戳。五个初始化先平均。验证只计分。

[TS2Vec](https://github.com/zhihanyue/ts2vec) 适配为短序列上的四级膨胀残差卷积、时间掩码、重叠视图、实例及时间层级对比。[SimTS](https://sslneurips23.github.io/paper_pdfs/paper_11.pdf) 使用多尺度单层卷积，共享编码历史与未来，末态预测未来表征并停止目标梯度。二者均为 32 维、160 次更新的本地适配，不代表公开论文完整配置。普通监督先训练 MSE 编码器，再接统一头，另在明细中列出 direct。概率教师使用重拟合条件均值及独立校准残差，并以条件均值向量参与检索。

## 完整测试结果

下表为校正 Energy Score，越低越好。每格依次列冻结预测头 / 检索。以完整 8×4 路径的欧氏距离计算。对 32 条路径，经验分数从平均观测距离减去样本间距离和除以 2N²。校正版本将分母改为 2N(N−1)。CRPS 对每维用绝对值后取平均，同样报告两种口径。对于有依赖的近邻集合，有限集修正不保证无偏。

| 方法 | Electricity | Weather | Traffic |
|---|---:|---:|---:|
| 普通监督编码器 | 2.278 / 1.886 | 1.585 / 2.389 | 3.018 / 2.480 |
| 概率教师 | 2.557 / 1.922 | 0.831 / 2.115 | 3.596 / 2.672 |
| TS2Vec 适配 | 2.583 / 2.117 | 1.262 / 2.312 | 3.348 / 2.528 |
| SimTS 适配 | 2.459 / 1.884 | 1.155 / 2.298 | 3.471 / 2.513 |
| V-Hard | 2.444 / 1.931 | 1.705 / 2.464 | 3.430 / 2.709 |
| U-Hard | 2.440 / 1.931 | 1.705 / 2.463 | 3.431 / 2.709 |
| U-MultiSample | 2.432 / 1.929 | 1.705 / 2.467 | 3.429 / 2.707 |
| Relative MMD | 2.437 / 1.931 | 1.704 / 2.463 | 3.429 / 2.713 |
| FDG-Net | 2.434 / 1.931 | 1.770 / 2.461 | 3.408 / 2.698 |

![下游预测的完整对比](../../figures/fsv/forecast.png)

## 配对时间段推断

下表差值为 U-Hard 减 FDG-Net，正值有利于 FDG-Net。每个时间划分为 30 个相邻段，按 3 段循环块重采样 10000 次，保留局部序列相关。两个主数据集共 32 项一族，扩展 16 项另一族。时间分段受季节、结构性变化及长程自相关限制，不能解读成独立数据集重复。

| 数据 | 任务 | 平均差 [95% 区间] | 正向时间段 | Holm p |
|---|---|---:|---:|---:|
| Electricity | 头 | +.00672 [−.01182,.02269] | 21 | 1 |
| Electricity | 检索 | −.00035 [−.00605,.00523] | 17 | 1 |
| Weather | 头 | −.06472 [−.09358,−.03897] | 1 | .0032 |
| Weather | 检索 | +.00227 [−.03367,.04258] | 12 | 1 |
| Traffic | 头 | +.02246 [.01786,.02755] | 29 | .0016 |
| Traffic | 检索 | +.01157 [.00421,.02020] | 20 | .0265 |

[全指标含 CRPS、MAE、RMSE、90% 覆盖率、宽度与计时](../../results/fsv/aggregated/forecast_summary.csv) · [全部校正检验](../../results/fsv/statistics/forecast.csv) · [时间段](../../results/fsv/aggregated/forecast_blocks.csv) · [逐起报点](../../results/fsv/aggregated/forecast_origins.csv.gz) · [训练成本](../../results/fsv/aggregated/real_cost.csv)。

推理计时为 CPU 单线程批处理每起报点的微秒数。encoder_us 与 query_us 分开记录。Teacher 使用预计算均值，需另加[独立实测线性推理耗时](../../results/fsv/aggregated/forecast_audit.csv)。该审计逐折确认训练和目标时间不重叠，并独立复算 1210 个检索分数，最大误差 2.67e−15。预测头的 90% 名义区间在三个数据集的候选覆盖率均不足，分别约为 75.0%、62.6%、72.9%。结果不支持概率校准或真实 Oracle 几何恢复。
