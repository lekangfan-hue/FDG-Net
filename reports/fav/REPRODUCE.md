# FAV 复现与归档

## 先校验

基线 eae263dc031284bac40db891b83a5b2eec5febd8，预注册 f264a68bc86afce91b91333641859d1cc2fda340，最终分支 fav-final-algorithm-validation，标签 fdg-net-final-scientific-freeze。工作目录为 /home/xyl001/zjy_work/FDG-Net-fav。建议在独立新 worktree 中重建，保留原始结果。请从仓库根目录执行。Python 3.10.14，版本见 [environment.log](../../results/fav/log/environment.log)。训练使用两张 RTX 4090，脚本使用 CUDA 12.6。

~~~bash
export PYTHON=../FDG-Net/.venv/bin/python
export FSV_RAW=/home/xyl001/zjy_work/FDG-Net-fsv/results/fsv/raw
export MATC_RAW=/home/xyl001/zjy_work/FDG-Net-matc/results/matc/raw
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$PYTHON" -m experiments.fav.bundle tracked
"$PYTHON" -m pytest -vv tests/test_rag*.py tests/test_hierarchical_attribution.py tests/test_em_replicate_independence.py tests/test_nested_variance_unbiasedness.py experiments/v2_3_2_theory_validation/tests.py tests/fsv tests/matc tests/fav
~~~

在其他环境把 PYTHON 指向含项目依赖的解释器。tracked 仅验证 Git 内证据。完整验证要求恢复本地目录和旧数据。先核对 [complete.json](../../results/fav/complete.json) 的 manifest_sha256，再按 [清单](../../results/fav/artifact_manifest.csv) area 解析路径。repository 与 local 相对本仓库根，inherited 相对 FSV_RAW。local 对应 /home/xyl001/zjy_work/FDG-Net-fav/results/fav/raw，约 3.5 GiB。还原时从实验机原路径复制整个 raw 树，保留层级。旧 FSV 和 MATC 原始归档按各自 [FSV 指南](../fsv/REPRODUCE.md)和 [MATC 指南](../matc/REPRODUCE.md)恢复。Git 不包含检查点和模拟缓存。没有机器副本时需按下方命令从生成器再构造。真实源数据按 real_sources.json 的 URL 和 file_sha256 校验，先在独立 FSV worktree 重建 real 教师与监督对照。单独使用统计表或重绘图不需要 GPU 和旧模型。

~~~bash
"$PYTHON" -m experiments.fav.bundle
"$PYTHON" -m experiments.fav.check
~~~

## 从头重建

在新的独立 worktree 运行，不能在历史 FSV/MATC 目录执行。历史种子审计和旧 smoke 依赖两个旧归档，合成生成也可以直接使用已提交的 seed_audit.json、streams.json。种子扫描读取父目录的同项目历史登记，新增 worktree 可能改变扫描计数。数据准备阶段先验固定。默认十个数据进程，四个训练进程。仅对设备中断的任务从同一配置恢复，已完成目录在校验通过后跳过。若独立文件损坏，先保存失败副本，在新 worktree 中恢复其原始副本或重建相同种子任务。不得继续使用校验失败的输出。

~~~bash
"$PYTHON" -m experiments.fav.audit
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m experiments.fav.smoke
bash experiments/fav/launch.sh prepare
WORKERS=4 bash experiments/fav/launch.sh run
bash experiments/fav/real.sh
"$PYTHON" -m experiments.fav.invariants
"$PYTHON" -m experiments.fav.evaluate
"$PYTHON" -m experiments.fav.analysis
"$PYTHON" -m experiments.fav.check
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -m experiments.fav.accounting
"$PYTHON" -m experiments.fav.figures
"$PYTHON" -m experiments.fav.reports
"$PYTHON" -m experiments.fav.bundle build
~~~

本次执行在各自缓存就绪后并行执行训练与准备。上方串行顺序保持依赖关系。训练采用 PyTorch 确定性算子、禁用 TF32，固定初值、批次与 dropout 随机种子。硬件、库版本和时间戳会影响哈希，尤其运行时间和图形元数据。原始快照按 SHA-256 核对，新运行按配对数据、容差与统计量复核。build 仅在新副本生成新的清单。时间统计不可要求逐位相同。

## 数据路径和脚本

- 合成缓存位于 results/fav/raw/数据种子，context、oracle、center、A8_8、A8_128、A128_8、A128_128 各有回执。留一子目录保存 pool 和 ref，normalized 保存 11 维特征标准化参数。模型位于 trained/初始化/条件/尺度/臂，包含 model.pt、outputs.npz 和 complete.json。输出包含 160 步损失、批次和嵌入。留一仅编码源训练与目标测试。
- 真实模型位于 raw/real/数据集/初始化/臂。完整逐起点评分为 downstream_origins.csv.gz，时间配对见 downstream_blocks.csv。旧常规监督和教师采用原始回执，不重复训练。real.py 不把测试结果作为训练输入。
- [方法实现](../../experiments/fav/method.py) 的 terms、coefficients、channels、FDGNet 和 loss 对应计量、归一化、网络与目标。[训练](../../experiments/fav/engine.py)、[评估](../../experiments/fav/evaluate.py)、[配对统计](../../experiments/fav/stats.py)、[检验族](../../experiments/fav/analysis.py)、[独立复算](../../experiments/fav/check.py)分别记录运行、测试、推断与核验。
- scores.csv 保留各种子、初始化、臂、条件和机制，integer_results.csv 保留独立复算的两倍正确数。各族的 pairs.csv 与 statistics.csv 记录原差和统计量，比例乘 100 得百分点。scale_intervention.csv 的空白表示纯数值检查或未安排重训。迁移目标无有限教师评价，教师列留空。

## 论文图表索引

[绘图代码](../../experiments/fav/figures.py)读取 [results/fav](../../results/fav/)，[figures/fav](../../figures/fav/) 各图提供 PDF、PNG 与保留文本的 SVG。叙述章节单独维护，reports.py 从统计表生成 E1–E5。

| 图 | 内容 | 对应文件 |
|---|---|---|
| [1](../../figures/fav/figure_01.pdf) | 研究问题与模型 | formal_method.md、method.py |
| [2](../../figures/fav/figure_02.pdf) | 尺度与梯度 | invariants.csv |
| [3](../../figures/fav/figure_03.pdf) | 原始骨干与干预 | primary、components、scale 各族及 scale_summary.csv |
| [4](../../figures/fav/figure_04.pdf) | 双因素与基线 | main_results.csv、factorial_results.csv、external_statistics.csv |
| [5](../../figures/fav/figure_05.pdf) | GMM | mechanism_summary.csv |
| [6](../../figures/fav/figure_06.pdf) | M/R | budget_summary.csv、budget_statistics.csv |
| [7](../../figures/fav/figure_07.pdf) | 真实间隔 | margin_summary.csv、margin_statistics.csv |
| [8](../../figures/fav/figure_08.pdf) | 留一迁移 | transfer_summary.csv、transfer_statistics.csv |
| [9](../../figures/fav/figure_09.pdf) | 预测与检索 | downstream_statistics.csv |
