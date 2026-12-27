# NEXT-011 复现说明

在独立仓库主目录运行以下 PowerShell 命令。Python 3.12，审计环境的完整依赖见 [锁定列表](requirements.txt) 和 [A0](evidence/A0.json)。`$Upstream` 指向已有的原作者只读 clone。原始图、录音、模型和分数矩阵沿用上一阶段的本地资产，路径与指纹见 A0 及各阶段归档。树级核验不会读取 NEXT-007 的官方 test 样本。

## 从逐样本归档重建表图

此部分只需独立仓库 Git 归档，创建两个新空目录。统计脚本无需访问媒体、分数矩阵和上游仓库。

```powershell
$Audit = (Resolve-Path runs/QARC-NEXT-011).Path
$Assets = 'E:/QARC-Research-Assets'
$Work = Join-Path $Assets ('NEXT-011-reproduce-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $Work | Out-Null
$Base = Join-Path $Work 'cleanroom'
git -c core.autocrlf=false worktree add --detach $Base 291c20dccf36e61989482aaa788482236e3891e1
py -3.12 -m venv (Join-Path $Work 'venv')
$Py = Join-Path $Work 'venv/Scripts/python.exe'
& $Py -I -m pip install -r "$Audit/requirements.txt"
& $Py -I -m pip check
foreach ($Label in @('first','second')) {
    $Out = Join-Path $Work $Label
    New-Item -ItemType Directory -Path $Out | Out-Null
    & $Py -E -s -B -X utf8 "$Audit/rebuild.py" --repo $Base --out $Out
    if ($LASTEXITCODE -ne 0) { throw "Statistics failed for $Label" }
    & $Py -E -s -B -X utf8 "$Audit/figures.py" --json "$Out/tables-rebuilt.json" --out "$Out/figures"
    if ($LASTEXITCODE -ne 0) { throw "Figure generation failed for $Label" }
}
$First = Join-Path $Work 'first'
$Second = Join-Path $Work 'second'
& $Py -E -s -B -X utf8 "$Audit/cleancheck.py" --first $First --second $Second --out $First
```

成功时核对 203 新表格单元与 13 个复用格。3 个 CSV 和 6 张图的哈希在同环境两次运行间一致。统一 JSON 校验只排除计时。其它平台的字体或 PDF 编码器可能改变二进制文件，统计哈希仍可独立比对。可用 `pdfinfo` 和 `pdftoppm -r 120 -png -singlefile` 从 PDF 逐页渲染检查。本次三份 PDF 各一页，核对标签、刻度、正负方向、分母和 NA。

## 用冻结分数重做独立可行性与证书验证

以下命令需要上一阶段配套数据盘。既有 Git 配置和本地资产指纹不匹配时，核验会报错并停止对应命令；求解差异将记录首个可复现实例。若需保存完整命令输出，用 `*>&1 | Tee-Object` 写到新日志并检查 `$LASTEXITCODE`。

```powershell
$Upstream = 'E:/QCRA/.qarc_remote_review'
& $Py -E -s -B -X utf8 "$Audit/snapshot.py" --repo $Base --upstream $Upstream --assets $Assets --out $First
& $Py -E -s -B -X utf8 "$Audit/snapshot.py" --repo $Base --upstream $Upstream --assets $Assets --out $First --train
& $Py -E -s -B -X utf8 "$Audit/verify_data.py" --repo $Base --assets $Assets --out $First --stage all
& $Py -E -s -B -X utf8 "$Audit/ablation.py" --repo $Base --assets $Assets --out $First
& $Py -E -s -B -X utf8 "$Audit/sensitivity.py" --repo $Base --assets $Assets --out $First
& $Py -E -s -B -X utf8 "$Audit/topology.py" --repo $Base --assets $Assets --out $First
```

`verify_data.py` 也可按 `diagnose`、`audio`、`certificates`、`m5`、`anti4` 分开运行。共同图和删边使用原始边的确定性盒传播及枚举。全图 LP 的变量覆盖原始节点及无锚点分量，以原始边作为约束。独立证书校验用整数原始可行性、双侧界和保守对偶端点校正。`20261228-next011-stratified-v1` 为哈希样本种子；同图配对 seed `20261228`、JPEG/删边 seed `20261227`。原始资料用于验收记录的回放和验证，无新配置搜索。

## 原始媒体抽查

视觉复用原 CUDA 环境，PyTorch 2.9.1+cu128，需已有权重及 GPU，AST 同环境使用 CPU。监督 ResNet 复用 TensorFlow 2.20.0 CPU 环境。JPEG 用独立环境的 Pillow 13.0.0/libjpeg-turbo 3.2.0。继承的模型依赖与公开输入索引可在 [NEXT-010](../QARC-NEXT-010/RUN.md)、[NEXT-007B](../QARC-NEXT-007B/README.md)、[NEXT-003](../QARC-NEXT-003/README.md) 查阅。

```powershell
$VisionPy = Join-Path $Assets 'public-rebuild-v1/.venv/Scripts/python.exe'
$SupervisedPy = Join-Path $Assets 'QARC-NEXT-009/tf-env/Scripts/python.exe'
& $VisionPy -E -s -B -X utf8 "$Audit/forward.py" --repo $Base --assets $Assets --out $First --stage vision
& $VisionPy -E -s -B -X utf8 "$Audit/forward.py" --repo $Base --assets $Assets --out $First --stage audio
& $SupervisedPy -E -s -B -X utf8 "$Audit/resnet_forward.py" --repo $Base --assets $Assets --out $First
& $Py -E -s -B -X utf8 "$Audit/forward.py" --repo $Base --assets $Assets --out $First --stage jpeg
```

归档包括三种不同的证据层级。第一层从公开逐样本记录重建统计和图。第二层从已留存的分数重算独立约束与证书。第三层从哈希匹配的原始媒体抽查前向。上游旧 v1 逐样本基线、训练集媒体全量比对、所有模型的全量原始前向及外部复核尚无本轮结果。

发布归档的文件哈希和冻结路径可用 `& $Py -E -s -B -X utf8 "$Audit/check_delivery.py"` 验证。 [发布清单](evidence/delivery.json)
