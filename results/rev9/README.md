# REV9 外部验证阶段快照

本次快照包含九套数据的 G 主训练、敏感性和尺度重训共 546 项，以及 P1 的 30 项预测拟合。严格检查为 INCOMPLETE。P2 尚未执行。未完成项见 [pending.csv](pending.csv)，请按 [check.json](check.json) 和 [job_status.csv](job_status.csv) 核对当前快照。

- [研究决策](../../reports/rev9/FINAL_DECISION.md) 与 [主张证据矩阵](../../reports/rev9/claim_evidence.md)
- [实验协议](../../reports/rev9/protocol.md) 与 [独立复算](../../reports/rev9/independent_audit.md)
- [论文图表](../../figures/rev9/) 与 [预测结果](../../reports/rev9/forecast.md)

原始数据、逐窗口缓存、模型和运行目录保留在实验机。时间切分清单无损压缩。在本目录执行以下命令可恢复 CSV 并与 freeze.json 中的 SHA-256 比对。

~~~bash
gzip -dk split_manifest.csv.gz
sha256sum split_manifest.csv
~~~

重新执行实验时请参照 [复现说明](../../reports/rev9/REPRODUCE.md)。在以 dbff127c1fa0fea065ef688edade8f9c7caf3ff7 为 HEAD 的独立工作树中复制本次新增的代码、配置、执行规范和报告协议，使用空的结果目录重新准备数据。已冻结的实验机按恢复流程继续。
