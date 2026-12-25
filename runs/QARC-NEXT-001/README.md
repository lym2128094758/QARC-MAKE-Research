# QARC-NEXT-001 执行归档

已完成资产搜索、公开元数据和真实层级预检、历史汇总复核、引用审计及 Phase 1–3 实施准备。逐图分数和 L1 原证书复核等待作者提供冻结资产。

|报告|用途|
|---|---|
|[01 原作者任务与当前进度](01_原作者任务与当前进度对照.md)|执行边界、版本与阶段对照|
|[02 资产完整性](02_实验资产完整性清单.md)|所获、缺失与可重建资产|
|[03 缺陷影响](03_旧版缺陷影响评估.md)|受影响统计、边界与六轨复算入口|
|[04 Phase 0](04_Phase0完成情况.md)|表 2、Wilson、图表与引用校订|
|[05 Phase 1–3](05_Phase1至3实施方案.md)|查询、模型、第二层级、多媒体和发布|
|[06 作者提供材料](06_需要原作者提供的材料.md)|按优先级列出最小移交清单|

[元数据执行回执](evidence/public-metadata.json) · [资产哈希与拓扑](evidence/asset-preflight.json) · [历史汇总计算](evidence/phase0-aggregate-check.json) · [模型与入口探测](evidence/resource-probes.json) · [文献核验](reference-audit.md) · [资产搜索](logs/discovery.log) · [执行日志](logs/execution.log)

## 可复现命令

在独立仓库根目录执行，使用 Python ≥3.11。元数据与汇总检查使用 NumPy 和标准库，逐图还需既有机制归档的 NumPy/SciPy。复核历史预览的构建还需 Matplotlib，抽取页面文字用 pypdf。仅在授权数据盘另起位置运行。换一种输出路径可重跑同一检查。

```powershell
$ref = "dfa52ae267cc1b1599f05e4836398f72c62e552c"
$run = "runs/QARC-NEXT-001"
$scratch = "E:/QARC-Research-Assets/replay-QARC-NEXT-001"
python -B "$run/public_metadata.py" --scratch "$scratch" --upstream E:/CASM --ref $ref --out "$scratch/public-metadata.json"
python -B "$run/asset_preflight.py" --public-inputs "$scratch" --annotation-candidate "$scratch/annotations-v4.csv" --annotation-candidate "$scratch/annotations-v5.csv" --upstream E:/CASM --ref $ref --out "$scratch/asset-preflight.json"
python -B "$run/phase0_check.py" --upstream E:/CASM --ref $ref --out "$scratch/phase0-aggregate-check.json"
```

历史分数就绪后，对 `vit`、`rn50`、`withdrawal`、`jpeg`、`noise-blur`、`l1-certificates` 分别使用新输出目录。没有匹配的冻结哈希时，输入会按轨道报错。

```powershell
python -B "$run/frozen_replay.py" --upstream E:/CASM --ref $ref --papers "$scratch" --sample-dir $env:QARC_VAL_DIR --track vit --out "$scratch/frozen-vit"
```

运行输出中的 `frozen_row` 通过作者保管的行键关联到原图。同规则验证的精确历史语义与原 LP 的浮点边界应分别归档。主要预算、候选模型和撤回协议见 [待签核草案](preregistration.draft.json)。
