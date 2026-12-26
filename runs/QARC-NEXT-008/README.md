# QARC-NEXT-008 · 真实撤回、JPEG 与论文证据

完成两套真实视觉数据的 M5 撤回、同动作空间的修复基线，以及 3,998 张 COCO-Stuff 图的真实 JPEG 探索。正式 NEXT-007 队列继续冻结。本轮只读取其两份已发布逐图结果作静态交接核对。 [冻结协议](protocol.json) · [冻结提交](https://github.com/lym2128094758/QARC-MAKE-Research/commit/4129cd928c268d4ecf5f7b792b7212df95e5af4c) · [主张—证据表](主张与证据.md)

## 主实验交接

NEXT-007 的正式主终点仍是 **118/2,751（4.29%）**，Wilson 95% 参考区间 **3.59%–5.11%**。本轮仅以发布的逐图最少可行子集重新核对，D 内最优 L0 为 0/1/2/3/4 的图数依次为 2,218、415、98、19、1；D 外 249 张，190 张联合不可行。该分布是补充描述。正式配置、图像、标签、原始分数和求解结果均保持原有记录。 [静态交接记录](evidence/formal-handoff.json) · [正式报告与 A 半径舍入审计](../QARC-NEXT-007/README.md)

## M5 · 两种撤回语义

用旧 Open Images 探索队列与 COCO-Stuff val 的已归档干净输入，两个图分别为 3,000×601 与 3,998×174。ViT-B/32 使用各自独立拟合的标准化 sigmoid、own top-4、ε=.10、τ=.20、δₗ₀=1。旧 Open Images 沿用 NEXT-002 历史 CUDA 模型精度的分数，COCO 沿用 NEXT-007B 的 FP32 分数。按 ID、轴、输入摘要和查询排名复核，正式锁定的旧图 K 数 134 与 COCO K 数 91 均吻合。样本只涵盖这些已观察到的隐藏事件。 [旧 Open Images 逐项摘要](evidence/old-m5-summary.json) · [COCO-Stuff 逐项摘要](evidence/coco-m5-summary.json)

撤回标签回归背景 τ 盒。预算内定义允许一项保留标签编辑，严格定义要求零项。精确策略同时最小化撤回数、保留编辑数、展示 L1，并按稳定标签 ID 打破并列。各图相同的 50 个随机次序用于两套定义；重采样先对每图随机重复取均值，再按原图配对重采样 2,000 次。

|数据集|保留编辑预算|事件数|精确平均撤回|最低置信|最高违规|随机|
|---|---:|---:|---:|---:|---:|---:|
|旧 Open Images|1|134|**1.209**|1.888|1.209|1.821|
|旧 Open Images|0|134|**2.209**|3.493|2.216|3.410|
|COCO-Stuff|1|91|**1.033**|1.835|1.033|1.647|
|COCO-Stuff|0|91|**2.033**|3.220|2.066|3.295|

- 精确解和三个基线在全部实际事件上都可行，随机每个预算分别完成 6,700 与 4,550 个可行试次。预算 1 的精确解均编辑一项，旧 Open Images 平均保留 2.791 项，COCO 平均保留 2.967 项。严格定义分别平均保留 1.791 和 1.967 项，保留编辑为零。两数据集每个事件从严格切到预算内都少撤一项。
- 预算 1 下，最低置信相比精确多撤 **0.679**（95% 配对区间 0.560–0.799）和 **0.802**（0.648–0.956），随机多撤 **0.612**（0.583–0.641）和 **0.614**（0.576–0.651）。最高违规在两批预算内事件与精确撤回数逐图打平；严格撤回分别有 1 张和 3 张多撤。例 `0528477bd8fc8d3f`，严格精确撤两项，最高违规撤三项。
- 全部事件的精确最优均取到这批个案的计数下界 `L0−保留编辑预算`，独立计算仍枚举实际可行域。精确下界未取到为 **0/225**（各预算）。完整表分别保留各基线的下界未取到次数、分布、保留与编辑、展示 L1 和配对区间。独立检查 **14,400** 个撤回/编辑角色分配，并校验 **3,499** 个可行撤回集合的完整恢复见证，未见失配。 [M5 表](evidence/m5-table.csv) · [M5 可编辑图](figures/m5-withdrawal.svg)
- 预算内精确解中，旧 Open Images 保留查询有 81 个明确正、7 个明确负、286 个未知，已知覆盖 88/374。COCO 保留查询有 111 个直接标注正、62 个按公开边推导的祖先、97 个未标注。两类标注的覆盖含义不同，本轮不报 F1 或准确率。 [标注覆盖表](evidence/m5-label-coverage.csv)

## 同动作空间的修复基线

在两套完整探索队列中，用相同的修正动作域比较局部 greedy 与 confidence-order 相对精确匹配的编辑数。COCO 复用 NEXT-007B 已审核的同配置结果，旧 Open Images 在独立标准化分数上用同一执行器评估。

|数据集|联合可行|greedy 次优|confidence-order 次优|confidence-order 平均多改（95% 配对区间）|
|---|---:|---:|---:|---:|
|旧 Open Images|2,824|0|452|0.292（0.265–0.320）|
|COCO-Stuff|3,905|0|476|0.207（0.190–0.226）|

两批 confidence-order 最大多改三项，典型真实图为旧 Open Images `026dfc628375111f` 和 COCO `000000040757`。局部 greedy 在本轮固定配置观察到零差，NEXT-005 已在另一真实 top-8 图束记录过 greedy 次优。联合不可行分别为 176 与 93，单独保留。 [逐格表](evidence/repair-baseline-table.csv) · [真实次优记录](evidence/real-baseline-gaps.json) · [可编辑图](figures/repair-baselines.svg) · [旧真实 greedy 反例](../QARC-NEXT-005/README.md)

## M6 · COCO-Stuff 真实 JPEG

复用 Pillow 13.0.0、libjpeg-turbo 3.2.0，4:2:0（subsampling=2），关闭 optimize 和 progressive。每档从同一冻结原 JPEG 解码为 RGB 后独立重编码一次，Q90、Q50、Q20 的 **11,994** 份输出 RGB 均变化。逐图保留原图、压缩 JPEG、压缩前后 RGB 的 SHA-256。第一批 16 张 clean 重放与归档 cosine 逐位一致，查询轴相同。干净基线用原归档结果，压缩分数用同一 COCO 独立拟合参数。两轨每档都有完整 3,998 个结果。 [编码与 GPU 回执](evidence/m6-inference.json) · [16 图重放](evidence/m6-clean-smoke.json) · [各档结果表](evidence/m6-table.csv)

|条件|固定 clean 查询 K/D|own 查询 K/D|共同 D|固定轨共同 D 差，百分点（95% 配对区间）|own 查询完全重合数|
|---|---:|---:|---:|---:|---:|
|Clean|91/3,833|91/3,833|3,833|基线|3,998|
|Q90|78/3,826|79/3,826|3,800|−0.342（−0.629 至 −0.079）|2,711|
|Q50|91/3,814|95/3,814|3,775|+0.026（−0.319 至 +0.373）|2,112|
|**Q20（预设固定轨重点）**|**113/3,801**|134/3,801|**3,755**|**+0.746（+0.320 至 +1.170）**|1,611|

Q20 固定轨在共同 D 内新增 46 个事件、消失 18 个、保留 63 个，46 张进入 D、78 张退出 D。作为全样本事件率，K/N 为 113/3,998（2.83%），clean 为 91/3,998（2.28%）。真实图 `000000072813` 在固定查询中由 L0=1 变为 3，`000000506279` 由 2 变为 0。Q90 的估计方向相反，Q50 的区间跨零。逐格报告独立 Wilson 参考区间、finite-only、共同 D、分母进出及可行性；配对差使用图像聚类重采样。复核 981 个配置状态，覆盖各压缩轨固定抽样、全部 K 状态翻转、联合可行性翻转和异常。没有独立求解失配、缺件或数值未决。 [详细配对证据](evidence/m6-summary.json) · [独立审计](evidence/m6-audits.json) · [可编辑图](figures/m6-jpeg.svg)

旧 Open Images JPEG pilot 作为并列档案。其 300 张主样本用旧干净五折标准化及不同筛选方案，固定轨 clean、Q90、Q50、Q20 分别为 10/276、6/276、9/272、13/277。旧 pilot 的 Q20 共同 D 差为 +1.48 个百分点，配对区间 −0.74 至 +3.80。没有重跑或合并两批。COCO 结果支持指定配置下的真实压缩敏感，方向随编码档和查询策略变化。 [旧 pilot 固定档案](evidence/archived-old-jpeg-pilot.json) · [原报告](../QARC-NEXT-004/README.md)

## 资源、复现与写作

本机 RTX 4070 Laptop GPU、CUDA 12.8、Torch 2.9.1+cu128。M5 与基线用时约 3.78 秒（旧 Open Images）、1.81 秒（COCO）。JPEG 编码和 GPU 推理含 smoke、加载与检查点写入 **71.76 秒**，峰值分配 **0.88 GiB**。M6 求解、独立枚举与统计约 **4.78 秒**。本地产物约 **46.5 MiB**，完整矩阵留本机。 [环境及存储](evidence/environment.json) · [JPEG 原始运行日志](logs/score.log)

使用 PowerShell 7 与既有环境。原本机目录为 `E:/QARC-Research-Assets/QARC-NEXT-008`。如需复跑，使用新目录并复制冻结协议；复用已经校验的本机分数时，直接运行后面的分析与验收命令即可。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$a = 'E:/QARC-Research-Assets'
$r = 'runs/QARC-NEXT-008'
$py = "$a/public-rebuild-v1/.venv/Scripts/python.exe"
$o = "$a/QARC-NEXT-008-replay"
New-Item -ItemType Directory -Path $o
Copy-Item "$r/protocol.json" $o
$f = '4129cd928c268d4ecf5f7b792b7212df95e5af4c'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
& $py -B -X utf8 "$r/m6_score.py" --assets $a --out $o --freeze $f
foreach ($stage in 'formal-handoff','old','coco','m6') {
    & $py -B -X utf8 "$r/analysis.py" --assets $a --out $o --stage $stage
}
$env:PYTHONPATH = "$a/QARC-NEXT-003/packages"
& $py -B -X utf8 "$r/publish.py" --out $o
& $py -B -X utf8 "$r/verify_release.py"
```

写作材料已齐备，可将正式主终点、探索性 M5/M6、第二视觉集、音频开发证据和负结果分开撰写。完整 v2 的独立第二领域、监督视觉验证和确认性 M6 仍在证据边界之外。 [主张与证据](主张与证据.md) · [文件 SHA-256 索引](evidence/artifact-index.json)
