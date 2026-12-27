# 独立文本层级复现

[研究报告](07_独立新数据集研究报告.md) · [结构统计](08_数据集结构统计.csv) · [每格结果](summary.csv) · [汇总证据](audit.json) · [图](text-forest.svg)

从仓库根目录运行。公开核对仅要求 Python 3.12 标准库，可执行 `python -B runs/QARC-LONG-002/C/verify.py`。它不访问本地分数，不能检查遗漏路径或训练来源。

完整复现实测环境为 Windows、Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1。绘图使用 Matplotlib 和 Microsoft YaHei。程序将本地下载及衍生文件置于 QARC_ASSETS 指向目录下的 QARC-LONG-002/C，不需要访问历史评测缓存。使用新目录不会覆盖首次运行的本地资产。将 [WordNet 许可](WORDNET-LICENSE.txt) 保留在所有材料副本中。

```powershell
$d = "runs/QARC-LONG-002/C"
$env:QARC_ASSETS = "E:/QARC-Research-Assets"
$cache = Join-Path $env:QARC_ASSETS "QARC-LONG-002/C"
New-Item -ItemType Directory -Force $cache | Out-Null
Copy-Item "$d/WORDNET-LICENSE.txt" $cache
foreach ($task in 'fetch','prepare','train','evaluate') {
    python -B "$d/$task.py"
    if ($LASTEXITCODE -ne 0) { throw $task }
}
python -B "$d/verify.py" --local
python -B "$d/summary.py"
python -B "$d/coverage.py"
python -B "$d/figures.py"
```

fetch 只取 Princeton 两个有固定摘要的归档。prepare 按已冻结的组和图清单核查。train 可按模型断点复用已校验的本地分数，空缓存重跑后与首次分数文件核对。平台间浮点差异会使此项中止，不能跳过而宣称复现。evaluate 重跑在缓存目录写回执，不改首次评估文件。coverage 仅引用 NEXT-010 旧验证、COCO 和 FSD 既有记录及本目录，无需重做其他历史研究。screen.py 是独立的 DBpedia 元数据备查，不影响主结果。复现不需要发布原始文本、词形词表、权重或完整分数。

[方案](PLAN.json)、[数据清单](sources.json)、[原始图](graph.json)、[代码版本勘误](provenance.json)、[公开验证](public.log)和[本地核验](local.log)各自保留。训练回执按模型保存在 centroid.json 和 linear-*.json。
