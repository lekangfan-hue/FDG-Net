# MATC 实验复现与审计

## 归档范围

实验工作树 /home/xyl001/zjy_work/FDG-Net-matc，基线 d3cddb6c967d6498a9d779f9332daa5edeb017d1。[预案](matc_protocol.md)在 d3176d5 冻结。[基线目录核验](../../results/matc/log/archive.log)在读入前通过。保留 [FSV 原始目录](../fsv/REPRODUCE.md)于相邻工作树 FDG-Net-fsv。可将环境变量 FSV_RAW 指向恢复的 results/fsv/raw。原始目录与本次新模型仅在实验机保留。Git 含源码、预设、表、报告、图、过程日志和[文件级索引](../../results/matc/artifacts.csv)。索引的 MATC 路径相对当前仓库，FSV_RAW 路径相对原归档根。索引和[自身摘要](../../results/matc/complete.json)不递归索引自身。

已有本地档案时只读核验，不需要重训。

~~~bash
export PYTHON=../FDG-Net/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$PYTHON" -m experiments.matc.bundle --verify
~~~

## 重新运行

在另一个干净工作树的仓库根目录使用上面的环境。需要相同版本的 FSV 原始数据、两张可用的 RTX 4090、足够的本地空间。运行前可在原工作树用 experiments.fsv.bundle --verify 复核基线。种子审计是首次使用 1601–1630 前的历史快照，保留已提交 JSON。重复审计时，先核对检索路径及是否已含本次新实验，不把本次实验本身算作前期探索。审计脚本复用 FSV 扫描器，扫描器第一条控制台字典中的旧区间是模板固定字段。最终 [seed_audit.json](../../results/matc/seed_audit.json) 与 [stream_audit.json](../../results/matc/stream_audit.json) 才是本次区间及实际随机流记录。

~~~bash
set -eo pipefail
d=experiments/matc
o=results/matc
mkdir -p "$o/raw" "$o/log"
"$PYTHON" -m pytest -vv -p no:cacheprovider tests/matc tests/fsv
"$PYTHON" -m experiments.matc.scale
bash "$d/launch.sh" scale
bash "$d/launch.sh" diagnosis
"$PYTHON" -m experiments.matc.gmm
WORKERS=3 bash "$d/launch.sh" prepare
"$PYTHON" -m experiments.matc.gmm confirm
"$PYTHON" -m experiments.matc.shares
"$PYTHON" -m experiments.matc.evaluate
"$PYTHON" -m experiments.matc.dynamics
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -m experiments.matc.check_gradients
"$PYTHON" -m experiments.matc.check
"$PYTHON" -m experiments.matc.secondary
bash "$d/launch.sh" confirm
"$PYTHON" -m experiments.matc.evaluate confirm
"$PYTHON" -m experiments.matc.check confirm
"$PYTHON" -m experiments.matc.secondary confirm
"$PYTHON" -m experiments.matc.plots
~~~

上面按依赖关系串行列出。实际合成数据准备在第一阶段训练期间执行，确认训练等第一阶段汇总核验后启动。原运行先单独执行 diagnosis 1501，其余通过 SKIP_SEED=1501 启动。设备负载不均时为 1523、1525、1527、1529 提前执行首初始化，主进程按哈希回执跳过已有模型。普通复现只需启动一次完整 diagnosis。early 文件为第一阶段尺度汇总的提前快照。1628 的 prepare 进程在历史输入已保存后中断，检查回执后只续跑该组，未更换种子。若中断，可对相同任务执行如下单组命令，保留旧日志。

~~~bash
CUDA_VISIBLE_DEVICES=1 "$PYTHON" -u -m experiments.matc.run prepare 1628
~~~

工作目录内每个模型完成后写入 JSON 回执。续跑先验证相关文件 SHA-256，已完成且一致的模型才跳过。不要在同一目录同时运行同一种子和初始化。仅在有意为新工作树生成新清单时运行不带 --verify 的 bundle，避免替换原始索引。计时、PDF 元数据和并发进程内存会随环境变化。

## 数据字典

- 每个正式种子的 raw/种子/S编号 下保留 FSV 接口格式模型，S6 文件名使用 M2，其他为 M8。旧组的 S0、S6、B 引用旧工件。所有 S1 仅作数学核验。
- fit 目录中的 A、N、C、D、E、F 为完整共享臂，后缀 m 为稳定掩码。U、N、O 后的 0–4 为单机制序号。G11 是 G1 加 GMM 序号 1。scores 表中 G2 代表各机制的单机制 Oracle，只有在 GMM 行才是正文的 G2。共享 C 的 GMM 行是 G3。新组仅拟合 GMM 的单机制 Oracle。
- NPZ 中 z 为最终嵌入，order 为每步训练面板，loss 为损失。pt 为模型状态。vectors.npz 的 grad、delta、share、probe_loss、probe_z 保留完整向量及固定批信息，theta_names 和 theta_sizes 指示参数拼接顺序。各机制梯度乘 share 得到对总体梯度的贡献。gradient_diagnostics 每行一个种子、初值、方法、时点、机制。negative_fraction 和 mean_cos 使用每批十个不同机制对，重复在五行中展示，不增加推断单位。
- G0.npz 保留 29 个混合高斯面板的状态后验、未来组分权重、组分距离矩阵、平方距离。新种子 sample 下保留同结构的 FSV context、A32_32 和 oracle。标签缓存中 U 和 V 的轴为面板、24 次历史拟合、5 次未来云、28 个点对。
- followup 与 confirmation 分别对应两个独立区间。scores 为初始化和机制级记录，pairs 为配对差，stats 为均值、标准差、置信区间、配对标准化差 dz、精确 p、正向数、平局和 Holm。secondary 是分机制探索族，单独校正，不替换预设检验。各表准确率均存比例，转为 pp 要乘 100。cost 的 seconds 为进程计时，含回执前的训练准备及指定探测，复用记录含原始时间，跨进程相加不能解释为端到端耗时。梯度探测时间单列，显存为 PyTorch 分配峰值，RSS 为进程峰值。
