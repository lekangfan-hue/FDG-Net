# 基线审计

独立 worktree FDG-Net-fav 从 origin/matc-mechanism-closure 的 eae263dc031284bac40db891b83a5b2eec5febd8 创建。fetch 未见更新。仓库无 AGENTS.md。已读 FSV 与 MATC 的协议、最终报告、证据矩阵、方法与理论，核对两代 train、FSV evaluate、MATC scale/gmm/check。旧结果只读。环境和回执见 [日志](../../results/fav/log/)，旧数据仅作复算和 smoke。两张 RTX 4090，PyTorch 2.7.1+cu126。旧测试 121 项、新测试 18 项通过，1501 旧参数精确复现，15 臂及四机制批次通过。

扫描 6615 个跟踪路径及 36944 个附加文件，候选登记无冲突。2883450 个新角色流与 9031740 个旧流无交集，34800 个新历史与 70760 个旧历史哈希无交集。见 seed_audit.json 和 streams.json。哈希排除直接重复，独立性仍依赖生成器。新数据准备与验证分离，冻结前未用新模型表现。

保留 C1–C6。[FSV](../fsv/final_scientific_report.md) 中有限历史和未来误差共同作用，排序可靠性取决于间隔、偏差及方差，方差不能当作错误概率。原生风险方向、逐项纠错与跨噪声稳定性未通过。组间贡献是主要收益来源。[MATC](../matc/matc_final_report.md) 显示异质尺度敏感、Oracle 组权重仍有收益、GMM 单机制 Oracle 网络仍近随机而统计特征可学。不继承梯度冲突缓解或普遍下游优势。上述结论不再重检。
