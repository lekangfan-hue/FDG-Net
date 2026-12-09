# UCOGL D1、D2 复现说明

这条分支基于 `54418a92be7acdaf9d392f7731b0d00cc8cbce38`。V2.3.1 补充分析在独立分支 `v2.3.1-robustness-completion`，基准为 `109025e62c3b98587cece5816fe245f602d8bf8f`。两个谱系各自保留原始结果。

在本工作树根目录使用本项目原有 PyTorch、NumPy、SciPy、pandas 和 Matplotlib 环境。原实验使用有空闲资源的 RTX 4090 及四个按数据种子和任务模式划分的互斥进程。下面是单进程顺序。多进程需在每个计算阶段使用 `--worker 0` 到 `--worker 3` 和 `--workers 4`，分别写日志，等待全分片完成后再运行报告。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=1
python -m experiments.ucogl_diagnostics.d1 pilot
python -m experiments.ucogl_diagnostics.d1_report pilot
python -m experiments.ucogl_diagnostics.d1 formal
python -m experiments.ucogl_diagnostics.d1_report formal
python -m experiments.ucogl_diagnostics.d1 controls
python -m experiments.ucogl_diagnostics.d2
python -m experiments.ucogl_diagnostics.d2_report
python -m experiments.ucogl_diagnostics.assessment
```

[预先冻结的预算、种子和主指标](../../configs/next_stage/diagnostic.yaml) 使用 E5 分区生成规则和原模型设定，正式种子与 Pilot 隔离。划分尺寸、输入模态、骨干、优化器和 140 次更新对全部 D1 方法一致。D1 的 A0、A1 和 A2 分别对应原 UCOGL 的 M2 Within Hard、A2 Soft BCE 和原始 UCOGL。A3、A4、A5 共用原始可靠性生成，只改变已定义的权重分配。

完整计算工件在工作树本地的 `outputs/UCOGL_D1` 与 `outputs/UCOGL_D2`。保留每个训练种子的检查点、嵌入、峰值显存和训练日志，原始 Oracle 面板保留抽样配置与校验信息。D2 的逐查询结果和邻居矩阵在各独立数据面板。Git 提交包含可复现代码、运行说明、逐种子汇总、统计和图表；大型缓存、检查点和逐查询二进制归档由本地工作树维护。

[初始审计](INITIAL_REPOSITORY_AUDIT.md)
