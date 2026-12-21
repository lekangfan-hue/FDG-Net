# P 轨道 | 独立长窗口适配

| stage | COMPLETE | IN_PROGRESS | PENDING |
| --- | --- | --- | --- |
| P1 | 30 | 2 | 184 |
| P2 | 0 | 0 | 540 |
| main | 450 | 0 | 0 |
| mid | 60 | 0 | 0 |
| pretrain | 0 | 0 | 5328 |
| scale | 36 | 0 | 0 |

每库四个时域共 36 项，每项 7 种方法各 3 个种子。P1 使用 DF 和 DistDF，P2 是额外的冻结特征迁移，含 A、H、I、SSGE_S5、随机固定编码器。完成三个配对初始化前不在时域均值表填入效果。全四个时域完成前不在按库均值表填入效果。各起点 MSE、MAE 保存在 P/库/时域/方法/种子/origins.npz。区块长度为预测长度，配对差先平均初始化再移动块自举。相邻窗口不能当作独立检验样本。

| dataset | horizon | arm | finished | planned | mse | mae | train_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | 96 | DF | 3 | 3 | 0.381 | 0.395 | 48.769 |
| ETTh1 | 96 | DistDF | 3 | 3 | 0.373 | 0.393 | 84.787 |
| ETTh2 | 96 | DF | 3 | 3 | 0.296 | 0.342 | 104.699 |
| ETTh2 | 96 | DistDF | 3 | 3 | 0.300 | 0.345 | 110.340 |
| ETTm1 | 96 | DF | 3 | 3 | 0.330 | 0.364 | 278.923 |
| ETTm1 | 96 | DistDF | 3 | 3 | 0.326 | 0.361 | 688.540 |
| ETTm2 | 96 | DF | 3 | 3 | 0.177 | 0.259 | 250.440 |
| ETTm2 | 96 | DistDF | 3 | 3 | 0.176 | 0.259 | 454.767 |
| ECL | 96 | DF | 3 | 3 | 0.139 | 0.237 | 4167.411 |
| ECL | 96 | DistDF | 3 | 3 | 0.138 | 0.236 | 6078.573 |

上表只列完成的训练单元，缺项见 job_status.csv。全部时域表见 forecast_by_horizon.csv，配对探索区间见 forecast_exploratory.csv。

## 完成配对的探索结果

按第一种方法误差减第二种方法误差报告。正值有利于第二种方法。任务计数只说明方向，不能当作独立样本。跨时域均值只在四个时域都有结果后显示在 forecast_by_dataset.csv。P1 的比较未使用 FDG 表示。

| metric | contrast | tasks | positive | negative |
| --- | --- | --- | --- | --- |
| MAE | DF minus DistDF | 5 | 4 | 1 |
| MSE | DF minus DistDF | 5 | 4 | 1 |

| dataset | horizon | metric | contrast | gain | low | high | block |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | 96 | MSE | DF minus DistDF | 0.008 | 0.004 | 0.012 | 96 |
| ETTh1 | 96 | MAE | DF minus DistDF | 0.003 | 0.001 | 0.004 | 96 |
| ETTh2 | 96 | MSE | DF minus DistDF | -0.005 | -0.008 | -0.002 | 96 |
| ETTh2 | 96 | MAE | DF minus DistDF | -0.004 | -0.006 | -0.002 | 96 |
| ETTm1 | 96 | MSE | DF minus DistDF | 0.004 | 0.001 | 0.008 | 96 |
| ETTm1 | 96 | MAE | DF minus DistDF | 0.003 | 0.001 | 0.005 | 96 |
| ETTm2 | 96 | MSE | DF minus DistDF | 0.001 | -0.000 | 0.002 | 96 |
| ETTm2 | 96 | MAE | DF minus DistDF | 0.001 | 0.000 | 0.002 | 96 |
| ECL | 96 | MSE | DF minus DistDF | 0.001 | -0.000 | 0.004 | 96 |
| ECL | 96 | MAE | DF minus DistDF | 0.001 | -0.000 | 0.002 | 96 |

## 复现范围

固定官方仓库和两个训练脚本中的逐时域设置。官方 Fredformer 脚本默认只启用 ETTh1，使用脚本内另外三套已给出的参数块。论文表注统一列长时域，PEMS 按 TimeBridge 脚本取 12、24、36、48。其他数据集取 96、192、336、720。ETT 用 Fredformer，其余使用 TimeBridge。多变量全通道，标准化单位。直接加载官方骨干和 cal_wasserstein，保留 joint forecast、upper_bound 及逐任务 alpha、var_weight。记录脚本超参数于 configs/protocol_P.yaml。

官方加载器测试 batch=1 配 drop_last=True，等价保留全部起点。这里向量化测试、显式 drop_last=False。训练和验证采用相同批量、按配对种子和轮次共享打乱序列，保留验证早停。PEMS 用第 0 特征，不加入日历。Weather 对日期、哨兵和缺口应用预注册审计，窗口集合因此可能不同。PyTorch、CUDA、种子和加载顺序与原作者环境不同，不声称逐值复制论文数字。

P2 每组在 P 训练区间内以相同折比例训练 8→8 编码器，包含首尾补齐的四通道，输出裁去重复项。固定历史表示取预测前最后 8 步。DF 与残差头同时训练，不更新冻结编码器。预训练和 G 不共用权重。
