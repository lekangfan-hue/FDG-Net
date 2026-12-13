# RAG-Net V1.0 仓库与数据审计

**Phase 0 通过。** 逐历史重复独立停止及 Proposition 3 的条件已完成代码验证。RAG-Net 的可靠性评测使用独立停止后重新计算的有限样本数组。旧版有限样本距离仅供复现对照，原始上下文、标准化尺度和高精度参考保持固定。能否进入网络阶段取决于单独的 Gate A。

## 版本和工作区

| 检查项 | 核验结果 |
|---|---|
| 仓库 | [lekangfan-hue/FDG-Net](https://github.com/lekangfan-hue/FDG-Net)，本地 origin 与该地址一致 |
| 理论冻结点 | `v2.3.2-theory-validation` 的 `4dfa3b3d781ce34ba93564cb93dfdbcb3ebf87c2` |
| 已审计的 R1 | `v2.3.2-r1-em-independence` 的 `990ad140e35d7abffd3488e85932e2ba1d188fb0`，直接父提交为上述理论冻结点 |
| 新工作树 | `FDG-Net-rag-net-v1` 的 `rag-net-v1` 分支，审计时 HEAD 为 `990ad140e35d7abffd3488e85932e2ba1d188fb0` |
| 修改保护 | 新分支从 R1 的提交建立，保留其他工作树中的全部未跟踪文件。记录 Git 状态时新分支已有本次审计输出，未发现既有跟踪文件的改动 |

[Git 现场记录](../../../outputs/RAG-Net/V1.0/audit/git_audit.txt)包含 `git status`、`git branch -a`、`git log -10 --oneline`、工作树和本地提交引用。R1 工作树的 `configs/trusted_r1/`、`experiments/trusted_r1/` 和 `outputs/trusted_r1/` 是此前本地复验工件。主工作树的 `reports/research_assessment/` 及 `configs/`、`experiments/`、`outputs/` 下的 `trusted_geometry/` 属于既有研究，两者均未引入对原跟踪文件的修改。此处基于本地 Git 引用核验。

## R1 验收及数据来源

R1 原提交中的[首批审计](../../V2.3.2_R1/BATCH1_FINAL_REPORT.md)验证了逐重复隔离，但只回放五个面板。原 100 次迭代上限下 Student-t 的 45 个拟合仍超容差。完整复验另存于相邻工作树 `../FDG-Net-v2.3.2-r1/outputs/trusted_r1/`。复验执行器为相邻工作树的 `experiments/trusted_r1/run.py`，使用 `configs/trusted_r1/plan.json` 及独立先导种子 91201–91203 冻结上限。单独检出 R1 的 Git 提交不会自动获得这些本地工件。

| 检查 | 实测 |
|---|---:|
| 新分支重新运行的独立性、嵌套方差、冻结理论测试 | 12 + 6 + 10 项全部通过 |
| 新面板及配套原始、精化参考 SHA-256 与回执匹配 | 400 / 400 组 |
| 机制 × 维度 × 数据种子 × 预算 | 5 × 4 × 20 × 20，共 8,000 格 |
| 逐重复 EM 拟合次数 | 400 × 4 个 M × 24 次重复，共 38,400 次 |
| 相同逐重复算法在上限 100 / 300 时未达容差 | 2,412 / 0 |
| 上限 300 时实际最大迭代数与最大终止残差 | 247，9.99998166 × 10⁻⁵ |
| 不重复的历史和未来随机流根 | 80,000 |
| 每面板不同连续工况个数 | 8 / 8 |

重新对照 V2.3.2 的 `refined`，每个面板的参考距离、间隔、稳定性掩码及四分桶均逐项一致。五种机制、维度 2/4/8/16、种子 2036–2055、M 为 16/32/64/128，R 为 8/16/32/64/128。M 统计同一上下文独立辅助历史窗数，R 统计每云未来路径数。固定 M 下跨 R 使用前缀，历史及未来流根总数按面板统计。此处计数只含历史和未来两个用途，不含上下文和标准化流。

逐重复停止规则只在单个历史重复内跨上下文取最大变化。真实统计假设还包括固定面板条件下历史重复独立同分布，给定该历史后各未来云独立同分布。扰动与置换测试检查实现依赖，随机根核验检查角色隔离。有限次模拟本身不能证明总体独立性。历史方差的负估计须保留。详见 [Proposition 3 数学审计](../../V2.3.2_R1/02_PROPOSITION_3_MATHEMATICAL_AUDIT.md)。

[测试日志](../../../outputs/RAG-Net/V1.0/audit/r1_theory_pytest.txt) · [400 个面板校验清单](../../../outputs/RAG-Net/V1.0/audit/r1_panels.csv) · [审计摘要](../../../outputs/RAG-Net/V1.0/audit/r1_audit.json) · [核验程序](../../../outputs/RAG-Net/V1.0/audit/verify_r1.py)

## 源码复用与边界

| 任务 | 原路径和入口 | RAG-Net 中的用途 |
|---|---|---|
| 共用编码器 | [TemporalEncoder.forward](../../../fdgnet/models/temporal_encoder.py#L32)、[DGCE.encode](../../../fdgnet/models/dgce.py#L76) | 仓库已有多尺度时间块编码器，未发现现成 TCN/GRU。各方法共享同一编码器和输出维度。 |
| FDAR 与硬排序 | [FDARLoss.forward](../../../fdgnet/losses/fdar_loss.py#L44)、[OracleRankingLoss.forward](../../../fdgnet/losses/ranking_loss.py#L33) | 保留原基准。原 FDAR 包含描述符及距离回归，原硬排序含间隔过滤，本版核心损失仅用协议中的序关系 softplus。 |
| 软排序和 MC-POS | [UCOGLObjective.forward](../../../fdgnet/ucogl/losses.py#L93)、[ordinal_targets / ordinal_bce](../../../fdgnet/mc_pos/losses.py#L13)、[within_triplets / repeat_probability](../../../fdgnet/mc_pos/soft_ordinal.py#L19) | 沿用共享锚点三元组索引。历史软目标及其温度、维度缩放仅作对照依据。 |
| 生成机制及后验 | [build / panel / Panel.draw](../../../experiments/v2_3_finite_sample_geometry/oracle.py#L26)、[compute_exact_posterior / sample_posterior_mixture_futures](../../../fdgnet/v2_2_1/oracle/posterior_sampling.py#L272) | 沿用五机制与后验抽样。每次历史拟合使用有限权重，最终评价使用冻结的高精度参考。GARCH 保留原粒子近似。 |
| 嵌套采样 | [historical_likelihoods / fit_weights / future_clouds / pair_to_triplets / margins](../../../experiments/v2_3_finite_sample_geometry/estimation.py#L14) | `fit_weights` 逐重复停止，`fit_weights_legacy_global` 仅供回放。固定三元组内两个距离复用相同锚点云。 |
| 轨迹映射与平方距离 | [transform_trajectories](../../../fdgnet/ucogl/distances.py#L58)、[energy_squared_v_pairs / diameter_components](../../../experiments/v2_3_2_theory_validation/energy_estimators.py#L7) | 保留原尺度和 1、0.5、0.25 的特征权重。校正 V 对角数值残差，U 的组内项仅用非对角样本，保留负 U。 |
| 方差估计 | [variance_components](../../../experiments/v2_3_2_theory_validation/variance_decomposition.py#L5) | 在带符号间隔数组上估计历史与未来分量，标签均值的方差另按历史均值样本方差除以 B。 |
| 参考与分桶 | [refined](../../../experiments/v2_3_2_theory_validation/reference_loader.py#L13)、[stable_gaps](../../../experiments/v2_3_1_robustness/analysis.py#L43)、[classify_reference](../../../experiments/v2_3_finite_sample_geometry/metrics.py#L48) | 评价方向来自平方参考间隔。保持原开方距离的绝对间隔排序和稳定性掩码，每桶 42 个三元组，避免重排后改变难度。 |
| 推断 | [interval / adjust / summaries](../../../experiments/v2_3_2_theory_validation/statistical_tests.py#L10)、[paired / holm_by](../../../experiments/mc_pos_final/stats.py#L17) | 在独立数据种子层聚合、自举、精确符号翻转和 Holm 校正。检验依赖零假设下独立种子差值符号对称。 |

## 需要补充的模块与隔离

1. `fdgnet/rag_net/` 下的 `estimators.py`、`nested_variance.py`、`reliability.py`、`supervision.py` 负责未截断平方 U/V 监督、两种方差、按整块历史双向分割和统一对照。严禁将高精度方向、真实间隔桶或稳定标签作为权重输入。
2. `fdgnet/rag_net/evaluation.py` 与 `experiments/rag_net_v1/` 负责独立重复、分层诊断和验收。统计分析用 [reliability.yaml](../../../configs/RAG-Net/reliability.yaml)。合并双向权重时仍按三元组计量有效样本量。
3. 仅在 Gate A 通过后，网络、损失和更新模块 `model.py`、`losses.py`、`training.py` 按 [smoke.yaml](../../../configs/RAG-Net/smoke.yaml) 做五方法端到端测试。V2.3 原 `panel` 对每个锚点独立生成连续工况，168 个比较来自全体 8 锚点，不能将其解释为同工况准确率。网络测试另用每面板一个公共可见工况，训练、测试分别用独立面板和独立种子。

## 本地复核

从新工作树运行以下命令，保留相邻 R1 复验归档和原 Python 虚拟环境。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ../FDG-Net/.venv/bin/python -B -m pytest -p no:cacheprovider -vv tests/test_em_replicate_independence.py tests/test_nested_variance_unbiasedness.py experiments/v2_3_2_theory_validation/tests.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../FDG-Net/.venv/bin/python -B outputs/RAG-Net/V1.0/audit/verify_r1.py
```
