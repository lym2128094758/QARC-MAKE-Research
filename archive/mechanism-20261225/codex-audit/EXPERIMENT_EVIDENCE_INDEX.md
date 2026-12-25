# 实验与原始证据索引

各行注明数据来源、运行关系和入口。跨环境复跑、同步复核和早期阶段的重复输入沿用原来样本单位。

|证据身份|内容|原始证据和运行入口|
|---|---|---|
|附件初步实验|随机图、前段 MILP 核对、半松弛遗漏对照和旧证书扰动|[附件初始结果](../evidence/initial.json) · [原始脚本](../initial_check.py)|
|附件的本地重复|两次本地执行生成相同 stdout，stderr 均为空。与附件初始结果的差异为 SciPy 版本|[重复运行原始 stdout](evidence/attachment-replay.json)|
|冻结算法复现|星图、全图 A 半径、撤回非单调、L1 伪下界、极小固定冲突、旧反链超时和不完整 L0 见证|[初次复现](evidence/legacy-first/legacy_audit.json) · [最终原始证据](../evidence/legacy_audit.json) · [实际日志](logs/legacy_verified.log) · [复现脚本](../tests/legacy_audit.py)|
|初次新版冒烟|空图 MILP 状态失败，保留完整失败回执|[汇总](evidence/initial-smoke/summary.json) · [逐例](evidence/initial-smoke/cases.jsonl.gz)|
|空图状态修复后首批全量|回归通过。后续正式批次沿用随机与网格输入，并加入定向用例|[汇总](evidence/first-full/summary.json) · [逐例](evidence/first-full/cases.jsonl.gz) · [stdout](logs/full_run.log)|
|Codex 正式 Windows 合成批次|A 层、L0/L1、撤回、分量算法、穷举、输入反例和证书对抗|[逐例](../evidence/windows-cases.jsonl.gz) · [汇总](../evidence/windows-summary.json) · [stdout](logs/validation.log) · [验证脚本](../tests/validate.py)|
|原归档跨环境复跑|相同输入在 Linux 回放，逐例最优值与状态对照。另含独立三节点穷举|[Linux 逐例](../evidence/linux-cases.jsonl.gz) · [Linux 汇总](../evidence/linux-summary.json) · [跨环境对照](../evidence/crosscheck.json) · [三节点穷举](../grid.py) · [独立复核脚本](../audit.py)|
|原归档再次运行|原归档目录上的回归，输入与正式批次相同|[原归档复跑](../evidence/archive-replay.json)|
|原本地交付 ZIP 解压冒烟|校验交付后脚本能执行，涵盖原定向和冒烟随机输入|[结果](evidence/archive-cleanroom/summary.json) · [逐例](evidence/archive-cleanroom/cases.jsonl.gz)|
|本次同步候选目录复核|使用现有配置在最终目录重跑，复验有限网格、旧脚本以及原始证据重建|[复核回执](evidence/sync-replay.json) · [回归日志](logs/sync-validation.log) · [旧脚本复跑](logs/sync-legacy.log)|
|性能基准|原始 7 次交错计时、输入图和恢复检查|[基准输入和原始计时](../evidence/timings.json) · [stdout](logs/benchmark.log) · [基准程序](../tests/benchmark.py)|
|单例命令行|星图预算内撤回与独立校验|[实例](../examples/four_node_star.json) · [原始输出](evidence/cli_smoke.json) |

[完整 JSON 索引](reports/08_完整测试结果.json) 包含无损重建所需的分片路径和摘要。证书测试的乘子、恢复向量、实际改动与撤回集均在合成逐例结果里。真实实验的输入盘点见[历史资产清单](reports/10_历史实验数据可复用性审查.md)。
