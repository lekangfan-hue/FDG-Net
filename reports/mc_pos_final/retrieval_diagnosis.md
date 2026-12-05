# 几何学习与未来分布检索诊断

历史 E5 使用两个任务模式，每机制重用一个冻结面板和模型种子。直接的 MC-POS 下游证据来自本轮每机制两个已训练确认性数据种子与一个模型种子。没有新增训练。以下为小样本描述。

| method | within_spearman | global_spearman | top_k_region_spearman | retrieval_regret | energy_score | marginal_crps |
|---|---|---|---|---|---|---|
| fdar | 0.2767 | 0.5865 | 0.0484 | 0.0254 | 0.7707 | 0.6119 |
| hard | 0.1836 | 0.2298 | 0.0456 | 0.0421 | 0.7726 | 0.6141 |
| majority | 0.1924 | 0.2565 | 0.0653 | 0.0396 | 0.7706 | 0.6122 |
| mc_pos | 0.2027 | 0.2704 | 0.0746 | 0.0389 | 0.7707 | 0.6122 |
| smoothing | 0.2554 | 0.3163 | 0.1041 | 0.0355 | 0.7698 | 0.6111 |
| ucogl | 0.2360 | 0.3125 | 0.1075 | 0.0363 | 0.7702 | 0.6113 |

MC-POS 的全局与真前十候选内部相关分别为 0.270 和 0.075。FDAR 的相应值为 0.587 和 0.048。下表以 MC-POS 减基线显示组内相关和跨集合遗憾，遗憾为正时表现下降。

| method | within_spearman | retrieval_regret |
|---|---|---|
| fdar | -0.0740 | 0.0134 |
| hard | 0.0191 | -0.0033 |
| majority | 0.0102 | -0.0007 |
| smoothing | -0.0527 | 0.0034 |
| ucogl | -0.0334 | 0.0026 |

## 历史 E5 冻结面板

| task_mode | method | global_spearman | top_k_region_spearman | retrieval_regret | energy_score |
|---|---|---|---|---|---|
| condition_aware | DGCE_FDAR | 0.8588 | 0.2698 | 0.0143 | 0.7759 |
| condition_aware | M1_global_hard | 0.6218 | 0.0601 | 0.0311 | 0.7788 |
| condition_aware | M2_within_hard | 0.6317 | 0.0693 | 0.0292 | 0.7780 |
| condition_aware | UCOGL | 0.5788 | 0.0980 | 0.0315 | 0.7784 |
| history_only | DGCE_FDAR | 0.8592 | 0.3525 | 0.0088 | 0.7784 |
| history_only | M1_global_hard | 0.4721 | 0.1263 | 0.0205 | 0.7781 |
| history_only | M2_within_hard | 0.5155 | 0.1474 | 0.0192 | 0.7796 |
| history_only | UCOGL | 0.5874 | 0.1356 | 0.0211 | 0.7829 |

## 同候选集度量检查

重复使用同一候选子库比较 Energy、64×64 经验 W1 和嵌入欧氏排序。W1 使用 LSA 与归一化欧氏地面代价，它有自己的有限样本噪声。Energy 与 W1 的 Jaccard 差异估计度量改变所带来的邻居差异，嵌入对同一 Energy 目标的非零遗憾说明度量一致仍可看到学习与近邻覆盖损失。

| method | energy_vs_w1_jaccard | z_vs_energy_jaccard | energy_regret_of_w1_neighbors | energy_regret_of_z_neighbors_same_subset |
|---|---|---|---|---|
| fdar | 0.2559 | 0.2897 | 0.0354 | 0.0223 |
| hard | 0.2559 | 0.1837 | 0.0354 | 0.0374 |
| majority | 0.2559 | 0.1912 | 0.0354 | 0.0360 |
| mc_pos | 0.2559 | 0.1935 | 0.0354 | 0.0360 |
| smoothing | 0.2559 | 0.2235 | 0.0354 | 0.0314 |
| ucogl | 0.2559 | 0.2126 | 0.0354 | 0.0327 |

## 表征健康

| method | embedding_effective_rank | distance_concentration_cv | hubness_skew | near_duplicate_pair_rate |
|---|---|---|---|---|
| fdar | 4.6620 | 0.4700 | 1.0233 | 0.0000 |
| hard | 9.5467 | 0.3661 | 0.8842 | 0.0000 |
| majority | 10.8986 | 0.3354 | 1.0982 | 0.0000 |
| mc_pos | 10.1446 | 0.3638 | 1.1196 | 0.0000 |
| smoothing | 11.6273 | 0.3102 | 1.0839 | 0.0000 |
| ucogl | 10.2941 | 0.3547 | 1.1603 | 0.0000 |

校准评分基于隔离测试未来观测。检索池由训练集观测轨迹构成，距离排序只决定邻居和权重。Hubness、距离集中、有效秩、局部半径和近零距离比例另列。跨组几何误差、候选库覆盖和估计度量差异可同时存在，本诊断没有随机干预来唯一分解它们的因果作用。

[全部诊断数据](../../outputs/mc_pos_final/retrieval_diagnosis/) · [几何与检索散点](../../outputs/mc_pos_final/figures/retrieval_geometry.pdf)
