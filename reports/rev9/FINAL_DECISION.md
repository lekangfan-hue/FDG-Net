# REV9 科学决策 | INCOMPLETE

时间戳 2026-12-21 21:08:26 +0800。协议 e1fa59ec666750b882cc1f465982ef9a56f2de7c83015c3bf87d04cf251011c0。当前完成 576/6630 个训练单元。G 全部运行，P 按实际回执计数。

| stage | COMPLETE | IN_PROGRESS | PENDING |
| --- | --- | --- | --- |
| P1 | 30 | 2 | 184 |
| P2 | 0 | 0 | 540 |
| main | 450 | 0 | 0 |
| mid | 60 | 0 | 0 |
| pretrain | 0 | 0 | 5328 |
| scale | 36 | 0 | 0 |

九套真实数据中，六套通过状态支持、参考稳定性和重抽条件。主族可估计 24 项，12 项参考不足。按 36 项统一校正共 0 项达到预注册优势标准。完整模型对等权的可用数据集均差 +2.349 pp，方向不统一。保留面板尺度不变性及有限采样证据。缺少层次化独立优势及统计结构普遍提升的真实数据证据。不能把本轮写成通用预测优势。FAV 的 C 类定位不变。

独立核查与执行差异见 independent_audit.md。

## 资源核算

| 项目 | 值 |
| --- | --- |
| 主训练、敏感性与重训 | 546.000 |
| 教师总耗时 s | 44.626 |
| G 神经网络训练 s | 103.200 |
| G 末轮编码 s | 3.392 |
| G 训练峰值显存 MiB | 302.357 |
| P 已完成单元训练 s | 12267.249 |
| P 已完成单元评估 s | 90.681 |
| P 已完成预训练组 | 0.000 |
| P 预训练已完成组总耗时 s | 0.000 |

计时为不同作业进程秒数相加，不等于墙钟。13 套训练池合计 47923200 条代理未来轨迹，包含四套敏感性。P 的训练和推理成本仅统计完成任务，进程中任务未计。P 训练预算上限见 estimate.json。

## 预测对比覆盖与方向

| metric | contrast | paired | positive | negative |
| --- | --- | --- | --- | --- |
| MAE | DF minus DistDF | 5 | 4 | 1 |
| MSE | DF minus DistDF | 5 | 4 | 1 |

差值为第一种方法减第二种方法，正值有利于后者。各区间见 forecast.md。仅作探索性描述。

## 长窗口完整性

| dataset | arm | tasks | mse | mae |
| --- | --- | --- | --- | --- |
| ECL | A | 0 | NA | NA |
| ECL | DF | 1 | NA | NA |
| ECL | DistDF | 1 | NA | NA |
| ECL | H | 0 | NA | NA |
| ECL | I | 0 | NA | NA |
| ECL | Random | 0 | NA | NA |
| ECL | SSGE_S5 | 0 | NA | NA |
| ETTh1 | A | 0 | NA | NA |
| ETTh1 | DF | 1 | NA | NA |
| ETTh1 | DistDF | 1 | NA | NA |
| ETTh1 | H | 0 | NA | NA |
| ETTh1 | I | 0 | NA | NA |
| ETTh1 | Random | 0 | NA | NA |
| ETTh1 | SSGE_S5 | 0 | NA | NA |
| ETTh2 | A | 0 | NA | NA |
| ETTh2 | DF | 1 | NA | NA |
| ETTh2 | DistDF | 1 | NA | NA |
| ETTh2 | H | 0 | NA | NA |
| ETTh2 | I | 0 | NA | NA |
| ETTh2 | Random | 0 | NA | NA |
| ETTh2 | SSGE_S5 | 0 | NA | NA |
| ETTm1 | A | 0 | NA | NA |
| ETTm1 | DF | 1 | NA | NA |
| ETTm1 | DistDF | 1 | NA | NA |
| ETTm1 | H | 0 | NA | NA |
| ETTm1 | I | 0 | NA | NA |
| ETTm1 | Random | 0 | NA | NA |
| ETTm1 | SSGE_S5 | 0 | NA | NA |
| ETTm2 | A | 0 | NA | NA |
| ETTm2 | DF | 1 | NA | NA |
| ETTm2 | DistDF | 1 | NA | NA |
| ETTm2 | H | 0 | NA | NA |
| ETTm2 | I | 0 | NA | NA |
| ETTm2 | Random | 0 | NA | NA |
| ETTm2 | SSGE_S5 | 0 | NA | NA |
| PEMS03 | A | 0 | NA | NA |
| PEMS03 | DF | 0 | NA | NA |
| PEMS03 | DistDF | 0 | NA | NA |
| PEMS03 | H | 0 | NA | NA |
| PEMS03 | I | 0 | NA | NA |
| PEMS03 | Random | 0 | NA | NA |
| PEMS03 | SSGE_S5 | 0 | NA | NA |
| PEMS08 | A | 0 | NA | NA |
| PEMS08 | DF | 0 | NA | NA |
| PEMS08 | DistDF | 0 | NA | NA |
| PEMS08 | H | 0 | NA | NA |
| PEMS08 | I | 0 | NA | NA |
| PEMS08 | Random | 0 | NA | NA |
| PEMS08 | SSGE_S5 | 0 | NA | NA |
| Traffic | A | 0 | NA | NA |
| Traffic | DF | 0 | NA | NA |
| Traffic | DistDF | 0 | NA | NA |
| Traffic | H | 0 | NA | NA |
| Traffic | I | 0 | NA | NA |
| Traffic | Random | 0 | NA | NA |
| Traffic | SSGE_S5 | 0 | NA | NA |
| Weather | A | 0 | NA | NA |
| Weather | DF | 0 | NA | NA |
| Weather | DistDF | 0 | NA | NA |
| Weather | H | 0 | NA | NA |
| Weather | I | 0 | NA | NA |
| Weather | Random | 0 | NA | NA |
| Weather | SSGE_S5 | 0 | NA | NA |

各任务级进度见 job_status.csv。缺口见 pending.csv。主轨证据见 geometry.md、scale.md 和 claim_evidence.md，独立补充轨见 forecast.md。
