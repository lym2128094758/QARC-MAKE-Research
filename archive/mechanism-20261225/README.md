# QARC 机制验证与复现 · 2026-12-25

本目录保存推理期层级审计的独立 CPU 实现与合成证据。正式协议参见[总纲](../NEXT_AUTHOR_HANDOFF_20261223.md)。未运行真实图片确认性实验，未修改旧实验与论文表格。

- [关键发现与反例](KEY_FINDINGS.md) · [八阶段调研及证据边界](literature/README.md) · [后续实验及交接](HANDOFF.md)
- [图结构与角色](qarc_v2/model.py) · [精确参照](qarc_v2/exact.py) · [匹配](qarc_v2/matching.py) · [优化](qarc_v2/optimization.py) · [独立证书](qarc_v2/certificates.py) · [分量分解](qarc_v2/decomposition.py)
- [历史来源](source_provenance.json)中的本地状态描述原始审计环境。当前归档以远端 dfa52ae 为基准。
- [Codex 数学与工程审计](codex-audit/README.md)包含完整报告、失败回执及原始日志。逐例数据与本目录共用原证据。 [证据索引与复现入口](codex-audit/EXPERIMENT_EVIDENCE_INDEX.md)

## 结果怎么读

|运行|证据|用途|
|---|---|---|
|初步验证|[3000 图与前 500 图整数规划](evidence/initial.json)|三个匹配目标均无失配，省去半松弛检查后 69 次错误。accepted=true 表示刻意扰动的证书被旧规则错误接受。|
|工程验证|[Windows 汇总](evidence/windows-summary.json) · [逐例](evidence/windows-cases.jsonl.gz)|15 个定向例、1200 个随机图、160 个网格例。1375 例通过，3540 组撤回预算对照。|
|独立复跑|[Linux 汇总](evidence/linux-summary.json) · [逐例](evidence/linux-cases.jsonl.gz) · [比对](evidence/crosscheck.json)|同一输入，目标和状态一致。424 条有输出字段差异，其中部分为并列解。另有 3456 个三节点穷举例，失配 0。|
|归档后回归|[本目录再运行](evidence/archive-replay.json)|重复工程验证，1375 例、0 失败，不叠加样本数。|

工程验证有 5500 次 L0 校验、14160 次撤回校验、2292 份闭合 L1 证书。上述均为检查次数。旧定义 119/804、新定义 82/823 为单项通过条件下的合成事件，分母不同。不得外推真实发生率。

![合成数据性能与事件数](figures/synthetic.svg)

[原始基准](evidence/timings.json)由 Windows 环境记录，预热后七次中位数，包含解恢复，排除建图和完整校验。左下是允许一次修改的撤回。601 节点稀疏森林、k=4 的 L0 匹配/枚举/MILP 分别为 3.78/27.34/10.97 ms；20 节点 k=4 的预算内撤回枚举可更快。图中各规模是不同输入，不能当作真实流水线吞吐。

## 复现

在本目录用独立 Python 环境运行。原交付锁文件对应 Python 3.14.5，Linux 实测复跑为 Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0。按环境选择依赖，绘图需额外安装 matplotlib。每次给测试指定新的输出目录。

~~~bash
python -m pip install -r requirements.txt
python -B -m tests.validate --out replay
python -B audit.py
python -B initial_check.py
python -B -m tests.benchmark --out timings-local
python -B plot.py
~~~

audit.py 核对跨环境逐例文件、基准中位数并运行 grid.py。旧模型反例见[回执](evidence/legacy_audit.json)和[脚本](tests/legacy_audit.py)。旧脚本回放需原仓库。原归档文件用本目录的 [SHA256SUMS.txt](SHA256SUMS.txt) 按 Git 原始字节核对。新增审计文件使用 [Codex 校验清单](codex-audit/SHA256SUMS.txt)。
