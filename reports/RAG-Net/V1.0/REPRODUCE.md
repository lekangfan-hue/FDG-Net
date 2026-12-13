# RAG-Net V1.0 复核说明

在 `FDG-Net-rag-net-v1` 根目录执行。完整重跑会刷新生成的结果、统计清单和检查点。建议在新的本地工作树重建结果，以便保留原运行。复核现有本机结果只需执行第一段命令。统计计算使用 CPU，模拟和网络运行指定 RTX 4090。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONDONTWRITEBYTECODE=1
PY=../FDG-Net/.venv/bin/python
OUT=outputs/RAG-Net/V1.0
"$PY" -m experiments.rag_net_v1.verify_run
```

[清单](../../../outputs/RAG-Net/V1.0/manifest.json)记录基线、实现提交和划分哈希。[逐文件索引](../../../outputs/RAG-Net/V1.0/artifact_index.csv)包括本机保留的面板、监督和检查点。大数组、模型及分面板中间表没有纳入 Git，重新检出后需要重建。验证器会从源文件 SHA、R1 复验输入、权重范围、历史和未来根、检查点末态、推理向量及逐面板评分重新核对，并刷新文件索引。比较原运行的文件完整性时应在刷新前以 Git 中原始索引为准。日志时间、环境标识和压缩封装可能变化。

## 输入数据

`../FDG-Net-v2.3.2-r1/outputs/trusted_r1` 有原运行的逐历史停止复验。若相邻工作树不存在，脚本回退到本工作树的 `outputs/trusted_r1`。两处都不存在时，从冻结 V2.3 和 V2.3.1 输入重建。R1 先导脚本只使用独立种子上的收敛诊断。

```bash
"$PY" -m experiments.trusted_r1.pilot
"$PY" -m experiments.trusted_r1.run --smoke
"$PY" -m experiments.trusted_r1.run
```

## 统计验证与绘图

按本次版本固定的 40 个前置用例执行，使用仓库默认 pytest 配置和以下参数生成 Gate A 所读取的测试日志。独立复算曾使用物理 GPU 1，单卡也可顺序运行。

```bash
set -e
"$PY" "$OUT/audit/verify_r1.py"
"$PY" -m pytest -p no:cacheprovider -q \
  tests/test_rag_{estimators,evaluation,nested_variance,no_leakage,reliability}.py \
  tests/test_em_replicate_independence.py tests/test_nested_variance_unbiasedness.py \
  experiments/v2_3_2_theory_validation/tests.py > "$OUT/audit/pre_gate_pytest.txt"
"$PY" -m experiments.rag_net_v1.calibrate
"$PY" -m experiments.rag_net_v1.repeat --smoke
"$PY" -m experiments.rag_net_v1.repeat --workers 6
"$PY" -m experiments.rag_net_v1.reliability_validation --smoke
"$PY" -m experiments.rag_net_v1.reliability_validation --workers 10
"$PY" -m experiments.rag_net_v1.statistical_analysis
"$PY" -m experiments.rag_net_v1.figures
```

## 训练小测和末态检查

`train` 首先读取 Gate A 判定与其依赖文件哈希。校验失败时停止。模型输入、监督和测试参考分开保存。五种方法共用一份训练数据。末尾的核验重新加载所有 10 个已保存模型，不执行优化。完整重放时应使用包含校验脚本的本地交付提交且保持源码与提交相同。

```bash
"$PY" -m pytest -p no:cacheprovider -v tests/test_rag*.py \
  tests/test_em_replicate_independence.py tests/test_nested_variance_unbiasedness.py \
  experiments/v2_3_2_theory_validation/tests.py > "$OUT/audit/all_pytest.txt"
"$PY" -m experiments.rag_net_v1.train
"$PY" -m experiments.rag_net_v1.verify_run
```

未提供任何启动 Phase 5 的命令。当前的统计表、图和训练报告分别对应评分验证和端到端流程检查。
