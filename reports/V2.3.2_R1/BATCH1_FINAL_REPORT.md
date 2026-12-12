# FDG-Net V2.3.2-R1 · Batch 1 验收

**结论。逐历史重复 EM、端到端隔离和 Proposition 3 推导通过。Batch 2 暂缓。** 在冻结的 100 次迭代上限和 \(10^{-4}\) 容差下，Student-t 的先导面板仍有 45 个拟合未收敛。该现象在旧终点也存在。带上限的拟合满足逐重复结构隔离，未收敛仍触发 Batch 2 启动限制。

## 保护与范围

| 项目 | 结果 |
| --- | --- |
| 冻结版本 | `v2.3.2-theory-validation` 指向 `4dfa3b3d781ce34ba93564cb93dfdbcb3ebf87c2`，冻结工作树干净 |
| R1 工作分支 | `v2.3.2-r1-em-independence` 从上述精确提交建立，使用独立工作树 |
| EM | 局部 \(T_b\) 使用同一历史重复内所有上下文的最大残差，达到容差即停。均匀初始化、更新公式、pseudocount、容差和上限沿用配置 |
| 诊断 | `em_iterations`、`em_converged`、`em_final_change` 在每个 \(M\) 下均有 \(B\) 个元素，归档轴顺序为 \((M,B)\)。原 `em_last_change` 仍记录 \((M,N,B)\) 的逐上下文残差 |
| 随机流 | 审计 83,600 个互异抽样流根。固定面板、固定预算下，历史和未来条件独立性依赖理想抽样模型。小规模扰动测试验证五种机制的实现隔离 |
| Proposition 3 | 总体全方差恒等式、iid 平衡设计的无偏性、交换和非交换的协方差项、负估计量推导均完成 |
| 回放规模 | 五种机制各一个 \(d=4\)、种子 2036 的面板。正式配置、五种机制、预算网格、分桶、Energy 定义、冻结归档和 Proposition 1、2、4 保留 |

## 验证结果

- 全部 146 个测试通过。包含 118 个原有 `tests/` 测试、10 个冻结 V2.3.2 理论与归档测试、12 个 R1 EM 和轨迹隔离测试、6 个 R1 方差测试。[逐测试结果](../../outputs/V2.3.2_R1/audit/test_summary.json)
- 480 个比较拟合中有 412 个新版提前停止并改变权重，最大权重差为 0.001210。每种间隔比较 2,016,000 个配对值，开方 Energy 的严格反转率为 1.282%。[新旧比较](03_EM_OLD_NEW_COMPARISON.md)
- 合成数据中独立、正协方差、负协方差三种设计的历史分量均值分别为 1.499790、1.052123、1.545676，理论值依次为 1.500、1.050、1.545。所有分量的最大误差为 2.011 个 Monte Carlo 标准误。[模拟验证](04_SYNTHETIC_VARIANCE_VALIDATION.md)
- 冻结报告的描述性方差恒等式依然成立。R1 给出其独立性前提的修订说明，旧版结果仍归属旧全局规则。[实现审计](01_INDEPENDENCE_AUDIT.md) · [完整数学证明](02_PROPOSITION_3_MATHEMATICAL_AUDIT.md)

## 复现

从 R1 工作树根目录运行下列命令。使用与归档匹配的 Python 3.10.14、NumPy 1.26.4、Torch 2.7.1+cu126。本次用相邻主工作树的虚拟环境与 RTX 4090 的 `cuda:0`。该入口执行测试、合成模拟、种子键枚举以及五个面板的配对比对，写入 R1 专用目录。使用相同环境复跑后，7 个审计文件的 SHA-256 校验值逐项一致。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ../FDG-Net/.venv/bin/python \
  -m experiments.v2_3_2_r1_audit --device cuda:0
```

代码入口包括 [EM 和未来云](../../experiments/v2_3_finite_sample_geometry/estimation.py)、[EM 归档诊断](../../experiments/v2_3_finite_sample_geometry/run.py)、[V2.3.1 历史基准回放](../../experiments/v2_3_1_robustness/em.py)、[两层方差](../../experiments/v2_3_2_theory_validation/variance_decomposition.py)、[审计生成器](../../experiments/v2_3_2_r1_audit.py) 与两套测试。[EM 测试](../../tests/test_em_replicate_independence.py) · [两层方差测试](../../tests/test_nested_variance_unbiasedness.py)
