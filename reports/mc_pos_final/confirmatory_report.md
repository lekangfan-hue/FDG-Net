# MC-POS 确认性实验

状态 **complete**。完成 2160 个模型训练，共用 20 个通过参考门槛的数据种子，各机制分别为 gaussian_var 20, gaussian_coupling 20, student_t_var 20, garch 20。每数据种子有 3 个配对模型种子。旧实验的种子未计入。下表只以 Within-Condition Spearman 为主指标。

| baseline | difference | ci_low | ci_high | p_paired_t_holm | p_sign_flip_holm |
|---|---|---|---|---|---|
| m1 | -0.0594 | -0.0889 | -0.0308 | 0.0007 | 0.0004 |
| m2 | -0.0513 | -0.0824 | -0.0212 | 0.0036 | 0.0039 |
| hard | 0.0224 | 0.0051 | 0.0385 | 0.0027 | 0.0017 |
| majority | 0.0089 | -0.0060 | 0.0225 | 0.1179 | 0.1180 |
| smoothing | -0.0225 | -0.0374 | -0.0080 | 0.0027 | 0.0035 |
| gap | -0.0101 | -0.0188 | -0.0022 | 0.0131 | 0.0149 |
| ucogl | -0.0288 | -0.0432 | -0.0149 | 0.0002 | 0.0002 |
| fdar | -0.0935 | -0.1205 | -0.0664 | 1.15e-06 | 3.05e-05 |

四机制宏平均先在相同的数据种子和模型训练种子内等权，随后按数据种子分簇。95% 区间用两阶段配对自举。每个机制及宏平均各有八个预定比较，分别做 Holm 校正。精确符号翻转检验假定零假设下独立数据种子级差值具有符号对称性。

[主统计和效应量](../../outputs/mc_pos_final/confirmatory/confirmatory_paired_tests.csv) · [逐方法与机制均值](../../outputs/mc_pos_final/confirmatory/confirmatory_summary.csv) · [功效情景](../../outputs/mc_pos_final/statistics/prospective_power.csv)
