# 数据来源与隔离

以 FAV 分支 dbff127 为起点。未发现适用的 AGENTS.md。git status、前序提交和硬件快照见 baseline.json。旧实验及未跟踪的历史研究文件保持原状。对四套 ETT 与两套 PEMS 的工作树、Git 数据路径及原有实验配置检索未发现既有验证登记。旧三库已在 FSV 和 FAV 评价，不能算新增外部数据。旧教师 U、间隔、方差和方向在本次重新生成时与归档逐值相同。

| dataset | category | cohort | raw_shape | frequency | rows | duplicates | gaps | missing | sentinel | main_overlap | primary_fields |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | ETT | new | (17420, 8) | h | 17420 | 0 | 0 | 0 | 0 | 1 | ["HUFL", "HULL", "MUFL", "MULL"] |
| ETTh2 | ETT | new | (17420, 8) | h | 17420 | 0 | 0 | 0 | 0 | 1 | ["HUFL", "HULL", "MUFL", "MULL"] |
| ETTm1 | ETT | new | (69680, 8) | 15min | 69680 | 0 | 0 | 0 | 0 | 0 | ["HUFL", "HULL", "MUFL", "MULL"] |
| ETTm2 | ETT | new | (69680, 8) | 15min | 69680 | 0 | 0 | 0 | 0 | 0 | ["HUFL", "HULL", "MUFL", "MULL"] |
| ECL | ECL | previous | (26304, 322) | h | 26304 | 0 | 0 | 0 | 0 | 1 | ["0", "1", "2", "3"] |
| Traffic | Traffic | previous | (17544, 863) | h | 17544 | 0 | 0 | 0 | 0 | 1 | ["0", "1", "2", "3"] |
| Weather | Weather | previous | (52696, 22) | 10min | 52704 | 1 | 9 | 270 | 81 | 0 | ["p (mbar)", "T (degC)", "rh (%)", "wv (m/s)"] |
| PEMS03 | PEMS | new | (26208, 358, 1) | 5min | 26208 | 0 | 0 | 0 | 0 | 1 | ["0", "1", "2", "3"] |
| PEMS08 | PEMS | new | (17856, 170, 3) | 5min | 17856 | 0 | 0 | 0 | 0 | 1 | ["0", "1", "2", "3"] |

main_overlap 是同折相邻完整训练窗有共享采样点的比例。Weather 保留首次出现的时间点，规则化后留空，未填补。缺失数含新增空行及 −9999。PEMS 只有样本索引，按官方加载器使用 data[:,:,0]，间隔按基准标注五分钟，未生成日历。全部主通道保留。Weather 主通道为原文件零基 1/2/5/12。四个高维传感器库另取四等分中点，见 sources.csv。

## 可追溯性

数据集清单对照 [DistDF 表 6](https://arxiv.org/pdf/2510.24574#page=18)。[官方代码](https://github.com/Master-PLC/DistDF/tree/21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9)锁定提交 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9。四套 ETT 直接读取该提交。其余数据未随该仓库提供。ECL、Traffic、Weather 复用 FSV 文件与 SHA-256 回执，PEMS 使用[公开基准镜像](https://huggingface.co/datasets/dunzane/time-series-dataset/tree/d89ac15b2bc948a00a06df6f880f8fdbff33bc5f/LSF/PEMS)固定版本。镜像格式与官方输入一致，缺少作者发布的逐文件校验值，无法声称与作者本地文件逐字节相同。代码授权与数据授权分开，未确认原数据再分发许可，原文件只保留本地。

| dataset | version | sha256 |
| --- | --- | --- |
| ETTh1 | 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9 | f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066 |
| ETTh2 | 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9 | a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b |
| ETTm1 | 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9 | 6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e |
| ETTm2 | 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9 | db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd |
| ECL | FSV 7e45845d54c5 | 7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad |
| Traffic | FSV cb06463d56fa | cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16 |
| Weather | FSV 34ee981d0731 | 34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63 |
| PEMS03 | d89ac15b2bc948a00a06df6f880f8fdbff33bc5f | 34859517425eded66a0014db63de54b95d0428c38890741a1710ed4d3b043de8 |
| PEMS08 | d89ac15b2bc948a00a06df6f880f8fdbff33bc5f | e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075 |

所有来源 URL、列序、异常区间与常量列见 results/rev9/sources.csv。split_manifest.csv 索引为左闭右开，past 指逐折可用完整历史与未来，角色 0/1/2 分别表示 Query、RefA、RefB，−1 不参与评估。P 训练组的精确支持由 pgroup 和相同训练边界确定，训练时保存 train.npz。测试索引在训练前冻结，不参与尺度和状态映射拟合。
