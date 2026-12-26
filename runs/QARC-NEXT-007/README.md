# QARC-NEXT-007 · Open Images 官方留出集正式主实验

冻结的 Open Images V4 官方 test **3,000/3,000 张**完成正式推理和求解。主终点为 **118/2,751（4.29%）**，Wilson 95% 参考区间 **3.59%–5.11%**。结果描述本批通过可访问性与去重筛选的图像。 [批准配置](approved.json) · [正式结果 JSON](evidence/prevalence.json) · [论文表 CSV](evidence/table-main.csv) · [论文表 LaTeX](evidence/table-main.tex) · [论文图 PDF](figures/open-images-test-primary.pdf)

## 正式结果

|指标|计数|比率|Wilson 95% 参考区间|
|---|---:|---:|---:|
|**条件隐藏暴露 K/D（主）**|**118/2,751**|**4.29%**|**3.59%–5.11%**|
|单查询符合预算 D/N|2,751/3,000|91.70%|90.66%–92.63%|
|全样本隐藏事件 K/N|118/3,000|3.93%|3.29%–4.69%|
|联合有解的条件率 finite-only|118/2,751|4.29%|3.59%–5.11%|

N 为分配并完成求解的图数。每图一个 top-4 查询束和一个预算，得到 3,000 个唯一图像查询束及 3,000 次束预算评估。D 要求四个 singleton 分别在至多一次锚点编辑内可修复，每次将其余候选还原为背景。K 统计 D 中联合需要至少两次编辑或不可行的图。本轮 118 个事件全部联合有解，其中 **98 个最优为 2 次、19 个为 3 次、1 个为 4 次**。190 张图联合不可行，全部在 D 外。另有 59 张图联合有解、但未通过 D 筛选。未决、缺图、超时及已报告数值边界均为 **0**。 [逐图正式结果](evidence/per-image.jsonl.gz) · [独立统计](evidence/independent-audit.json)

![固定留出集样本构成、主条件率与全样本事件率](figures/open-images-test-primary.png)

图左为总样本构成，图右显示主条件率 K/D 与按全部图计算的 K/N。横线是 Wilson 参考区间。官方 test 候选来自 90 层，采样经历可访问性和去重筛选。入样概率与层内方差不足以支撑复杂抽样推断，本轮不作总体加权或正式假设检验。 [抽样设计审核](../QARC-NEXT-006/evidence/design-review.json)

## 批准与冻结输入

项目实验负责人批准在冻结 test 上执行单项发生率分析。配置登记于 2026-12-26 12:56:31 UTC，运行前从 GitHub 回读批准提交 `53eba7f8d914ffd8ac0fc81c353af9ffdb110d01`，核对配置、协议、拟合参数与执行器哈希。沿用 ViT-B/32 FP32、TF32 关闭、仅用独立 validation 1,000 图拟合的标准化 sigmoid、own top-4、MID 字典序打破并列。阈值固定为 ε=.10、τ=.20、δₗ₀=1。逐张验证 test JPEG 的 SHA-256，独立核对 test、拟合与旧探索清单在 ID 和字节摘要上互斥。运行读取图像与冻结身份，未读 test 标签、重拟合、换图或增加正式比较。 [批准提交](https://github.com/lym2128094758/QARC-MAKE-Research/commit/53eba7f8d914ffd8ac0fc81c353af9ffdb110d01) · [运行前快照](evidence/provenance.json) · [媒体清单](../QARC-NEXT-005/evidence/holdout-full-test-manifest.csv)

官方 CLIP 权重和源提交按 NEXT-006 锁定值校验。推理原始矩阵为 **3,000×601**，cosine 与 logits 均为有限 float32，188 个批次重读核对无误。首批 16 张采用同图单张与批推理复核，cosine 最大绝对差 `2.53e−7`，logits 最大差 `2.67e−5`。公开层级保留 601 个节点、557 条 Subcategory 边、77 个弱分量和 45 个多父节点，排除原生 Part 边。 [批次及模型回执](evidence/score-receipt.json) · [首批精度证据](evidence/first-batch.json) · [公开数据说明](https://storage.googleapis.com/openimages/web/download_v4.html)

## 独立审计和异常处置

独立验证器从官方层级 JSON 建图，用直接边逆拓扑传播下界。每图枚举 16 个联合释放子集及 8 个 singleton 状态，核对原始边、背景盒、最少编辑数、所报修改集合及恢复见证。全量包含任务要求的 30 张 SHA-256(ImageID) 排序抽查、全部 118 个 K 事件及 190 个联合不可行。总计 **48,000 个联合释放子集、24,000 个 singleton 状态**，独立复算 N、D、K、Wilson 区间及未决界，最终核验通过。 [独立审计摘要](evidence/independent-audit.json) · [逐图独立证据](evidence/per-image-audit.jsonl.gz)

首轮审计用代数等价的 tanh 表达式观察到 64 个分数单元各有一个量化格差异。其中图 `7f4818069081d445` 的次要 A 半径差一个格，触发发布暂停。复核使用 NumPy 直接 logistic 公式重放冻结映射，确认与签核 SciPy expit 的格点一致。64 张受影响图的两种重建均产生相同的 L0 最优值、singleton 与全部释放子集可行性。修订限于独立审计程序，原始正式推理及主结果未重新运行。 [首轮异常](evidence/initial-audit-discrepancy.json) · [诊断日志](logs/audit-grid-diagnosis.log) · [审计修订记录](evidence/audit-revision.json)

## 适用范围与旧图敏感性

以下为已归档的 NEXT-006 **旧探索图**结果，ViT-B/32、own top-4、τ=.20。旧 3,000 张图在独立标准化下为 134/2,770，旧五折标准化为 134/2,791。独立 Platt 为 2/3,000，原生 sigmoid 和余弦仿射各为 0/3,000。这些记录说明固定预算下映射可改变事件率和条件分母。官方 test 上只运行签核映射的主终点。此前 COCO-Stuff 提供第二套视觉数据证据，独立领域、监督视觉模型、正式 M5/M6 及完整 v2 验收仍属另行任务。 [旧图尺度敏感性](../QARC-NEXT-006/evidence/vit-rehearsal.json) · [COCO-Stuff 探索性外部验证](../QARC-NEXT-007B/README.md) · [未取得的历史冻结材料](../QARC-NEXT-001/06_需要原作者提供的材料.md)

## 运行时间与复现

本机使用 RTX 4070 Laptop GPU、CUDA 12.8、Torch 2.9.1+cu128、Python 3.12.14。推理内部墙钟 **29.35 秒**，含 Python 启动的命令用时 **31.74 秒**，峰值显存分配 **0.88 GiB**。主求解内部 **0.65 秒**，完整命令 **1.91 秒**。独立复核约 **5.18 秒**。本机实验目录含完整分数和检查点，约 **33.2 MiB**，原始 JPEG、权重与完整矩阵留在授权数据盘。 [环境与时间快照](evidence/provenance.json) · [执行时间日志](logs/formal-execution.json)

从本仓库根目录使用 PowerShell 7。以下命令对新的本机目录执行同一签核规格，原始正式记录仍保存在 `E:/QARC-Research-Assets/QARC-NEXT-007`。若仅验证已完成的证据，用 `verify_release.py`。绘图使用既有 NEXT-003 的 Matplotlib 组件。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$a = 'E:/QARC-Research-Assets'
$py = "$a/public-rebuild-v1/.venv/Scripts/python.exe"
$src = 'runs/QARC-NEXT-006'
$run = 'runs/QARC-NEXT-007'
$cfg = "$run/approved.json"
$out = "$a/QARC-NEXT-007-replay"
if (Test-Path -LiteralPath $out) { throw 'Choose a new replay path' }
if ((Get-FileHash $cfg).Hash -ne '3139c7d2f810f6cb40d6479097898c96b26530b444cee34f511c9fd35da22cc6') {
  throw 'Configuration mismatch'
}
& $py -B -X utf8 "$src/confirmation_gate.py" --config $cfg
& $py -B -X utf8 "$src/next007_score.py" --config $cfg --execute --assets $a --out "$out/inference"
& $py -B -X utf8 "$src/next007_evaluate.py" --config $cfg --execute --assets $a --score-receipt "$out/inference/score-receipt.json" --scores "$out/inference/scores.npz" --parameters "$src/evidence/vit-parameters.json" --out "$out/eval"
& $py -B -X utf8 "$run/audit.py" --assets $a --out $out
& $py -B -X utf8 "$run/verify_release.py"
```

交付包括独立审计代码、逐图正式及复核记录、统计表、图和原始运行日志。 [证据文件 SHA-256 索引](evidence/artifact-index.json)
