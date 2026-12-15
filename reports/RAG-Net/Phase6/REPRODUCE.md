# Batch 1 复核与恢复

所有路径相对 Phase 6 工作树根目录。本机为 /home/xyl001/zjy_work/FDG-Net-phase6。使用 PyTorch 2.7.1+cu126、NumPy 1.26.4、物理卡 1 上的 RTX 4090。进程内设备名为 cuda:0。下文命令从仓库根目录运行。

## 核验现存归档

[工件索引](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/artifacts.csv) 按相对路径列出字节数与 SHA-256。先导 21 个文件，正式 600 个文件。每一组另有 run.json 记录来源版本、样本键、时间、预算及所有底层文件的哈希。正式原始工件共 749140076 字节，先导共 24984434 字节。Git 留存回执与正式 CSV、图表和日志，逐组二进制、模型及中间表存于本地。其他机器可按索引保持路径复制这些文件后逐项核验。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHON=../FDG-Net/.venv/bin/python
module=experiments.rag_net_hierarchical_attribution
"$PYTHON" -Bu -m "$module.verify_archive"
```

该只读命令核对清单、逐组签名、训练专用尺度与每步份额。没有原始工件时可单独运行 figures 从正式 CSV 重绘六张图。重绘 PDF 的时间元数据可能影响哈希，请在独立副本操作。

## 恢复与从头复现

如需重建缺失的大文件，另建一个该分支最终提交的干净工作树并使用上述环境设置。保留原归档。运行器会拒绝覆盖残缺组，因此将新结果定向至空目录。下列命令仅在新工作树中执行，先将已跟踪的输出整体改名保存，再恢复已提交的种子审计和训练探索诊断。

```bash
set -e
out=outputs/RAG-Net/Phase6/hierarchical_attribution
test ! -e "$out.saved"
mv "$out" "$out.saved"
mkdir "$out"
cp "$out.saved"/{.gitignore,seed_audit.json,exploratory_v11.csv,exploratory_v11_means.csv} "$out/"
bash experiments/rag_net_hierarchical_attribution/tests.sh
"$PYTHON" -Bu -m "$module.run" --pilot
"$PYTHON" -Bu -m "$module.gate"
"$PYTHON" -Bu -m "$module.run"
"$PYTHON" -Bu -m "$module.analyze"
"$PYTHON" -Bu -m "$module.crosscheck"
"$PYTHON" -Bu -m "$module.verify_archive"
```

首次审计在确认种子未使用时运行 audit。正式运行后相邻工作树可能已包含这些种子，复现沿用原审计。原始实验的正式运行将上述无参数 run 命令替换为六个进程，分别传入 --shards 6 --shard 0 至 --shard 5，每个数据种子仅在一个进程内运行。复现会有新的 Git 版本与时间戳，文件序列化环境也可能不同。保留原始工件及其签名可逐字节核验，重新生成时应另外核对标签、权重、排程、模型状态和指标。正式推断与独立复算必须在 30 组全部完成后依次进行。

## 数据字典

- train.npz 包含 x、conditions、训练标准化量、U、mean、history、future、h、f、mean_variance、cv、labels、triples、六种权重与随机根。每个权重数组按面板、方向、三元组组织，形状为 120 × 1 × 168。mechanism、panel、anchor 给出层级键。各 level_source 数组是目标位置到原始权重的行优先扁平索引。schedule 的轴依次是模型种子、步数、批内位置。
- gradients.npz 为首步更新前梯度。steps.csv 为逐步损失，runs.csv 为模型状态、标签、排程及预算摘要。每个模型生成一份末轮 pt 文件。模型名称由方法名和模型种子组成。
- reference.npz 和 reference.json 记录独立参考、流、稳定性、间隔分桶、尝试次数与检查结果。embeddings.npz 保存重载检查通过的预测。panel_metrics.csv 提供逐模型逐面板指标。
- 批次表共同主键为 data_replication、model_seed、method、step。panel_j 是第 j 个位置对应训练面板的零基索引，与 train_support.csv 的 panel_index 对应。slot_j 为该位置的权重份额。机制表按机制名分列。层级均值表按机制、面板种子、锚点逐级组合 group 列。全部比例和准确率在 CSV 中取 0 到 1 的数值，差值保留符号。
