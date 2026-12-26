# QARC-NEXT-007B · COCO-Stuff 真实视觉机制验证

在 COCO-Stuff 164K 的官方 COCO 2017 val 上，用 **1,000 张拟合图** 和 **3,998 张分析图** 完成 ViT-B/32 与 RN50 的真实推理、机制对照和穷举复核。主结果支持隐藏暴露现象在第二套视觉数据上出现。结果随分数映射和查询配置变化，适用范围限于这批图像和这个浅层森林。Open Images 的 NEXT-007 正式 test 仍未打分。 [冻结协议](protocol.json) · [冻结提交](https://github.com/lym2128094758/QARC-MAKE-Research/commit/f25e2a7c96bb585c5b784216cacd3d4404efe1bf) · [逐格数据](evidence/cells.csv)

## 数据、标注与层级

COCO JPEG 由官方 `images.cocodataset.org` S3 桶取得，PNG 来自 COCO-Stuff 作者维护的网站。两种 ZIP 各核验 5,000 个 val 成员的尺寸、CRC 与 SHA-256，并使用 COCO `instances_val2017.json` 核对 ID、宽高及图片许可字段。直接 HTTPS 域名证书名称不符，使用官方桶的 S3 HTTPS 入口。范围下载中两段 JPEG 传输截断，重试后校验通过。分割流程只读取 5,000 个验证掩码，未解包训练条目。COCO 图片许可按官方元数据逐图带回，注释与 COCO-Stuff 代码按发布方公布的 CC BY 4.0；本仓库交付摘要及数值证据。 [COCO-Stuff 发布页](https://github.com/nightrome/cocostuff/tree/5ca37b5a352cf8a4cd1fa39eaf5e2e36c00595db) · [COCO 下载](https://cocodataset.org/#download) · [下载与哈希回执](evidence/source-receipts.json) · [故障日志](logs/source-probes.log)

分割像素 255 为 void，其他像素加 1 对齐官方 `labels.txt`。标注原轴有 91 个 thing 候选和 91 个 stuff 类，11 个没有对应分割标注的 thing 类排除后，分析集中实际观察到全部 **171** 个有效标签。分析图的像素加权 void 占比 **4.13%**。逐图保留原始面积、直接出现标签、按保留边推导的祖先和 void 比例。未出现类别与 void 无法提供显式负证据，标签或祖先推导未进入模型打分、样本选择或主机制判定。 [原面积与推导证据](evidence/image-annotation-areas.jsonl.gz) · [样本摘要](evidence/cohort-summary.json)

作者的 COCO-Stuff 164K README 直接引用旧项目的层级原图。同一发布者的 `CocoStuffClasses.m` 提供机器可读父子表。程序从源码提取 182 条叶子边，再独立沿原图红线追踪父节点，全部吻合。机制轴保留 157 个明确叶子和 17 个上位概念，共 **174 节点、101 条边、73 个弱连通分量、56 个孤立节点**，最大深度为 1，无环、无多父。原始 171 标注类仍全部用于标注摘要。图筛选排除人工根、室内外场景分组、非类属的部分／材料关系及 14 个开放残差类，叶节点可在图中作为孤立项保留。同义的 food、furniture 组分别合并为一个 ID，每条出边仍指回其官方来源行。父叶节点全都各自编码文本提示、对真实图像独立打分。 [发布方机器可读层级](https://github.com/nightrome/cocostuff10k/blob/5fe3850d547ae4b21d73307dd156dfc5c5c61c5c/dataset/code/CocoStuffClasses.m) · [原图](https://github.com/nightrome/cocostuff10k/blob/5fe3850d547ae4b21d73307dd156dfc5c5c61c5c/dataset/cocostuff-labelhierarchy.png) · [逐边核对](evidence/publisher-edge-audit.json) · [最终边表](evidence/edges.csv)

去重覆核旧公开重建 3,000、独立拟合 1,000、未评分官方 test 3,000 的字节与可用感知指纹。test 仅用前轮发布的 ID 和去重摘要。本轮核对 **47,497,500** 个涉及 COCO 的图对，无跨源字节等同，有两条与旧探索图的联合近哈希，按协议保守排除 COCO 图 `000000284623`、`000000552902`。余图固定 SHA-256 顺序划分，前 1,000 为拟合，其余 3,998 为分析。ID 命名空间、感知哈希和固定分割均无法证明彻底排除裁切重用或预训练重合。 [冻结清单](evidence/cohort.jsonl.gz) · [去重与异常](evidence/dedup-and-failures.json)

## 实跑结果

两模型使用 NEXT-006 的官方 CLIP 权重、预处理和提示模板，FP32、TF32 关闭，先在 16 张拟合图核对批次与单图。ViT、RN50 的 cosine 最大差分别为 `2.09e−7`、`2.83e−7`。标准化按 1,000×174 的拟合 cosine 全元素计算总体矩，ViT `μ=.184760885, σ=.026039142`，RN50 `μ=.134241317, σ=.025791223`，两者独立矩重建差均为 0。没有用分析集重估或选择超参数。 [ViT 拟合参数](evidence/vit-fit-parameters.json) · [RN50 拟合参数](evidence/rn50-fit-parameters.json)

主配置为 own top-4、`ε=.10, τ=.20, δ_L0=1`。N 为已分析图数，D 为每项查询单独至多改一次且可行，K 为 D 内联合仍超预算或不可行。修正语义允许选定锚点改到整个 `[0,1]`，旧语义把它继续限制在 τ 盒内。每次单查询会将其他候选还原成带 τ 盒的背景节点。

|模型，标准化 sigmoid|N|修正 K/D，Wilson 95%|旧限幅 K/D|修正 D/N|修正 K/N|联合不可行，修正／旧|
|---|---:|---:|---:|---:|---:|---:|
|ViT-B/32|3,998|**91/3,833，2.37% [1.94%, 2.91%]**|93/3,833|95.87%|2.28%|93／165|
|RN50|3,998|**94/3,925，2.39% [1.96%, 2.92%]**|98/3,925|98.17%|2.35%|38／73|

主格的共同 D 等于各自 D，无进出，条件联合不可行均为 0，因此 finite-only 的分子分母相同。ViT 的 2 个旧事件消失、91 个保留，RN50 的 4 个旧事件消失、94 个保留，均没有新增。按图配对重采样 2,000 次，修正减旧的共同 D 差分别为 **−0.052 个百分点**，95% 百分位区间 **−0.131 至 0.000**，以及 **−0.102 个百分点**，区间 **−0.204 至 −0.025**。精确 McNemar 的探索性 p 分别为 .50 和 .125。稀疏翻转下的百分位区间和精确检验一并保留。Wilson 和配对结果描述冻结样本及预设配置，不能外推至完整 COCO 或作为确认性显著性结论。 [ViT 统计与转移](evidence/vit-mechanism-summary.json) · [RN50 统计与转移](evidence/rn50-mechanism-summary.json)

|预设敏感性，修正 K/D|ViT-B/32|RN50|
|---|---:|---:|
|标准化 top-1，τ=.20|0/3,836|0/3,932|
|标准化 top-4，τ=.15|73/3,442|96/3,501|
|标准化 top-4，τ=.30|39/3,997|25/3,998|
|标准化 top-8，τ=.20|299/3,833|303/3,925|
|原生 sigmoid，全部 5 格均相同|0/3,998|0/3,998|

原生 sigmoid 下，各预设格在两种语义中都无隐藏事件。主 top-4 的查询集合与标准化逐图相同。固定绝对预算时，原生变换压缩了分数差，同一批图的 K 与 D 仍会变化。top-1 的零事件通过结构负对照。 [比例图](figures/coco-real-dataset.pdf)

## 独立审计与真实反例

每模型保存 39,980 条配置级图束记录，每条含修正和旧限幅两个结果。每种映射的每一幅图在主格分别穷举两个语义各 16 个释放子集。共检查 **511,744 个联合释放子集**，另逐项枚举 singleton。独立反向传播只用直接边，检查匹配最优值、已选集合的可行性以及恢复见证的全部边和盒约束。各配置重新从逐图记录复算计数和配对转移，无失配、缺件、超时或数值未决。分析图在每个模型内去重为 11,994 个图像查询束。配置次数、独立图数和 K 一律分别统计。 [复核清单](evidence/release-verification.json) · [ViT 逐图](evidence/vit-per-image.jsonl.gz) · [RN50 逐图](evidence/rn50-per-image.jsonl.gz)

- **旧限幅真实反例**。ViT 图 `000000206579` 的 top-4 含 cake、person、oven、food。新旧 D 均成立。穷举显示旧限幅需 2 次编辑，修正只需 1 次。修正见证把 food 从约 .62065 调至 1，旧语义上界约 .82065。其他五个主格旧限幅事件翻转一并保留。
- **同动作空间基线**。标准化主格中，confidence-order 在 ViT 的 3,905 个联合可行状态中有 476 个次优，RN50 为 468/3,960。最大差均为 3 次编辑。例如 ViT 图 `000000092177` 的最优只释放 food，按置信排序还释放 kitchenware。次分析 top-8 的最大差为 7 次。各配置的局部 greedy 没有出现次优，所有实际次优候选均按模型、映射、图、预算、查询集合去重并经穷举复核。不能据此断言 greedy 在一般 DAG 最优。 [ViT 真实反例](evidence/vit-real-counterexamples.json) · [RN50 真实反例](evidence/rn50-real-counterexamples.json)
- **历史交接**。四节点星图引用已存档反例。本轮核验公开重建的 ViT、RN50、SigLIP 每份都是 3,000×601，ID、MID 顺序和矩阵哈希一致。作者历史冻结抽样索引、clean NPZ、标注校准 sidecar、逐事件及原始 L1 证书仍缺。 [四节点星图原审计](../../archive/mechanism-20261225/codex-audit/reports/02_数学公式审计与反例.md) · [旧 Open Images 矩阵证据](evidence/open-images-bridge.json) · [历史待移交清单](../QARC-NEXT-001/06_需要原作者提供的材料.md)

## 时间与资源

本机 RTX 4070 Laptop GPU，8,188 MiB 显存，CUDA 12.8、Torch 2.9.1+cu128、Python 3.12.14，AMD Ryzen 9 7845HX 12 核 24 线程、15.21 GiB 内存。

|阶段|ViT-B/32|RN50|
|---|---:|---:|
|1,000 图拟合推理|9.38 秒|9.19 秒|
|3,998 图分析推理|22.03 秒|25.32 秒|
|分析预测吞吐（含加载）|181.5 图/秒|157.9 图/秒|
|CPU 求解及统计|29.49 秒|28.10 秒|
|Torch 峰值显存分配|0.88 GiB|0.71 GiB|
|分析 NPZ 加载／建图|8.60／3.06 ms|8.87／2.04 ms|

冻结顺序前 100 张图，单位 ms，同一图累计全部分析格和语义。写盘为 gzip 调用时间，GPU 预处理与前向按批计时另存。CPU 全链 P50/P95 为 6.14/7.77 和 6.26/7.22。最慢五 ID、实际耗时和吞吐见逐图计时表。JPEG 范围验证下载及提取约 92.6 秒，验证集掩码范围过程 42.0 秒，两路并行。附带全流式下载也在后台完成，原始日志保留。 scratch 含两类缓存约 4.66 GiB。 [环境与资源](evidence/environment.json) · [ViT 前 100 图](evidence/vit-runtime-first100.json) · [RN50 前 100 图](evidence/rn50-runtime-first100.json)

|阶段|ViT P50 / P95|RN50 P50 / P95|
|---|---:|---:|
|图像读取校验与解码|2.98 / 4.17|3.31 / 4.77|
|单项|0.183 / 0.325|0.204 / 0.317|
|两语义联合|0.719 / 0.871|0.718 / 0.799|
|独立穷举与见证|4.267 / 4.571|4.271 / 4.449|
|写盘|0.123 / 0.688|0.123 / 0.687|

## 复现与研究边界

已锁定图与样本的实际运行命令如下。存在完整推理检查点时按哈希复用，`solve.py` 要求同模型输出目录内尚无逐图求解文件。要做全量复验，在新数据目录准备 `media/jpg` 与公布的冻结清单一致的文件。下载入口、两个发布方 Git 提交和文件哈希见协议及来源回执。绘图使用 NEXT-003 本地 Python overlay，未安装新增组件。

```powershell
$a = 'E:/QARC-Research-Assets'
$out = "$a/QARC-NEXT-007B"
$py = "$a/public-rebuild-v1/.venv/Scripts/python.exe"
$r = 'runs/QARC-NEXT-007B'
$freeze = 'f25e2a7c96bb585c5b784216cacd3d4404efe1bf'
$env:OPENBLAS_NUM_THREADS = '2'
foreach ($m in 'vit','rn50') {
  foreach ($role in 'fit','analysis') {
    & $py -B -X utf8 "$r/score.py" --assets $a --out $out --freeze-commit $freeze --model $m --role $role
    if ($LASTEXITCODE) { throw "$m $role failed" }
  }
  & $py -B -X utf8 "$r/solve.py" --out $out --freeze-commit $freeze --model $m
  if ($LASTEXITCODE) { throw "$m solve failed" }
}
$env:PYTHONPATH = "$a/QARC-NEXT-003/packages"
& $py -B -X utf8 "$r/release.py" --assets $a --out $out
```

完整来源媒体和权重留在授权数据盘。正式 NEXT-007、临床领域验证、监督视觉架构验证和正式 M6 不在本轮范围。COCO-Stuff 为额外独立视觉样本证据，RN50 仍属于 CLIP，浅层森林也不能代替多父 DAG 的真实验证。 [交付文件索引](evidence/artifact-index.json)
