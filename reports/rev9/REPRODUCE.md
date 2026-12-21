# REV9 复现与续跑

工作树 /home/xyl001/zjy_work/FDG-Net-fav，原 FAV 提交 dbff127c1fa0fea065ef688edade8f9c7caf3ff7。执行规范为根目录 FDG-Net_REV9_Codex.md。协议哈希 e1fa59ec666750b882cc1f465982ef9a56f2de7c83015c3bf87d04cf251011c0，快照位于 results/rev9/e1fa59ec666750b882cc1f465982ef9a56f2de7c83015c3bf87d04cf251011c0/protocol。大文件、临时模型及依赖留在本机。本次未提交 Git。新机器先复制规范和 REV9 代码、测试与配置。使用独立新工作树重建，保留旧目录。官方源码锁定 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9，POT 0.9.7.post1 与 torch-dct 0.1.6 安装在本地 raw/deps。FSV_RAW 指向旧 FSV 原始目录，必须包含三个真实数据 CSV 与原始教师回执。四套 ETT 在官方仓库，PEMS 缺失时 audit 按固定版本下载。原数据哈希、形状与来源见 sources.csv。

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
export PATH=/home/xyl001/zjy_work/FDG-Net/.venv/bin:$PATH
mkdir -p results/rev9/raw results/rev9/logs reports/rev9
git clone https://github.com/Master-PLC/DistDF.git results/rev9/raw/official
git -C results/rev9/raw/official checkout --detach 21b050fc230d35c7e1c4507c8da3dcd81dc9e1b9
python -m pip install --target results/rev9/raw/deps --no-deps POT==0.9.7.post1 torch-dct==0.1.6
python -m experiments.rev9.run audit --config configs/rev9.yaml
python -m pytest -q tests/rev9 > results/rev9/logs/tests.log
python -m experiments.rev9.run smoke --datasets ETTh1 PEMS08 --validation-only
python -m experiments.rev9.run freeze --config configs/rev9.yaml
python -m experiments.rev9.run geometry --all --resume
python -m experiments.rev9.run scale --all --resume
python -m experiments.rev9.run forecast --all --resume
python -m experiments.rev9.run summarize --all
python -m experiments.rev9.run check --strict
~~~

已冻结现场只运行需要恢复的阶段，不能重做 audit/freeze。检查 tmux ls 和 P1_gpu、pretrain_gpu、P2_gpu 日志，已有运行实例不要重复启动。本机 Traffic 需要激活重计算，见 independent_audit.md 和 results/rev9/runtime_v1.json。先确认 rev9_external 与 rev9_runtime 均已退出，再从工作树根目录用以下命令恢复。运行中的队列每约 30 分钟刷新一次汇总。重现执行策略时使用对应的 scripts/rev9 版本及归档中的 runtime_v1 文件。

~~~bash
tmux new-session -d -s rev9_runtime 'bash scripts/rev9/launch.sh resume'
~~~

每个 P 任务保存最后完整轮的优化器、学习率、早停、模型和轮次，完整任务按回执跳过。P 结束自动汇总与严格检查。训练进行中可以单独运行 summarize 和 check，缺作业时严格检查必须返回非零码。每次刷新会把图表和 CSV 复制到协议目录 summary。render.py 只负责排版，协议内冻结的 infer.py 生成统计量。

G/数据集/main 或 mid 下模型目录按臂和初值存储，out.npz 包含损失、排程、历史索引和表示。km8、pc8、km16 保存状态、角色块、参考矩阵及模型距离；km 的可用参考另存自举次数矩阵和效应数组。scale/数据集下为实际重训。P/数据集/时域/方法/初值下为逐起点误差与回执。pretrain/数据集/组号存训练池和专用模型。按日期清单和原始窗口可复建统计。初次未来扰动测试发生内存排列导致的微小数值差，固定训练输入排列后逐值通过。失败和恢复日志保留在 logs/。
