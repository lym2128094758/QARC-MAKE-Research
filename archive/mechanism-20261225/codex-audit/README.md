# Codex 数学与工程审计

本目录补齐本地审计的完整报告、早期运行证据、执行日志和复现入口。源码位于上一级研究目录。原始 Windows 验证与跨环境证据继续共用各自的归档文件。

1. [Codex 执行摘要](CODEX_EXECUTION_SUMMARY.md) 汇总各阶段实际工作与运行核验。
2. [最终总报告](reports/00_最终总报告.md) 和 [数学公式与反例](reports/02_数学公式审计与反例.md) 说明公式错误、反例和修复。
3. [实验与证据索引](EXPERIMENT_EVIDENCE_INDEX.md) 连接每项实验、结果和原始输出。
4. [本地与远端比对](comparison/LOCAL_REMOTE_COMPARISON.md) 记录去重依据及每个文件的同步处置。
5. [已知局限](KNOWN_LIMITATIONS.md) 和 [真实实验准备](reports/11_下一阶段实验准备清单.md) 说明待取得的输入、作者需锁定的口径和验证边界。

## 指定交付物

|编号|文件|
|---|---|
|00|[最终总报告](reports/00_最终总报告.md)|
|01|[项目现状及工程审计](reports/01_项目现状及工程审计.md)|
|02|[数学公式审计与反例](reports/02_数学公式审计与反例.md)|
|03|[新旧代码差异](reports/03_新旧代码差异报告.md)|
|04|[算法实现清单](reports/04_算法实现清单.md)|
|05|[算法正确性验证](reports/05_算法正确性验证报告.md)|
|06|[独立证书验证](reports/06_独立证书验证报告.md)|
|07|[性能及复杂度](reports/07_性能及复杂度测试.md)|
|08|[完整测试结果 JSON](reports/08_完整测试结果.json)，通过分片索引原样重建|
|09|[失败与修复记录](reports/09_失败案例与修复记录.md)|
|10|[历史数据可复用性审查](reports/10_历史实验数据可复用性审查.md)|
|11|[下一阶段准备清单](reports/11_下一阶段实验准备清单.md)|

[源码](../qarc_v2) · [测试](../tests) · [依赖](../requirements.txt) · [配置](../experiment_config.json) · [复现说明](reproducibility/README.md) · [新增归档哈希](SHA256SUMS.txt)
