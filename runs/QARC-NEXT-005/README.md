# QARC-NEXT-005 · 分数尺度、真实反例和独立数据

复用 NEXT-004 的三模型分数、四种映射和原查询轴。完成 **27,000 次同步缩放**和 **27,000 次固定绝对预算**的新评估，回放一条真实 greedy 反例，准备 **3,000 张未评分评测候选**与 **1,000 张独立拟合候选**，并核对 FSD50K+AST 的特征、标签和开发样本。 [锁定协议](protocol.json) · [主张边界与作者待决策](主张与待决策.md)

## 1. 分数、动作域与预算的正仿射变换

若每个节点分数与恢复值同作 `y=a x+b`（`a>0`），子节点与父节点的分数差乘 `a`，所以边容差 `ε`、非查询盒半宽 `τ`、L1 阈值均乘 `a`。变量域 `[0,1]` 变成 `[b,a+b]`；固定锚点跟随变换。绝对分数阈值若存在，也变成 `aθ+b`。各释放集合的可行性由可逆的见证变换保持，最优 L0 次数和 D/K 不变，A 半径乘 `a`。

本轮用 `a=1/2,b=1/4` 和显式物理域整数适配器绕开历史 `[0,1]` 硬编码。源值在两倍格点中表示，变换后仍精确。ε 由 .10 变为 .05，三档 τ 各减半，L1 阈值由 .15/.30 变为 .075/.15。全图按 601 节点、557 边和 77 个弱分量计算，保留 63 个孤立节点。固定原 ViT-clean top-4，先做 16 张，再完成三模型同一 3,000 图。同步组 27,000 次的 L0、D/K、不可行和 A 半径全相符；18,205 个联合可行个案的正逆见证均通过。144 条独立反向传播枚举与 27 组独立物理 L1 LP 复核无差异。 [逐格 CSV](evidence/affine-cells.csv) · [L1 阈值决定](evidence/physical-l1-decisions.json) · [尺度图](figures/affine-fixed-synchronized.pdf)

固定 `[0,1]` 和原 `ε/τ` 后，相同排序产生不同结果。对本题约束，将任意恢复分数逐分量裁切到 `[.25,.75]` 会保持锚点、τ 盒及容差非负的差分约束，并且 L0、L1 不会增加。因此固定组外围域的放宽无法改善这些最优量，差异来自绝对参数相对尺度的变化。以下为 `τ=.20`、固定 ViT-clean 查询的 `K/D`。`D` 是所有单查询 L0 不超过 1 的图数，`K` 是其中联合超预算的图数。证据还给出 `N`、`D/N`、`K/N`、Wilson 95%、联合不可行和 finite-only 口径。配对 bootstrap 按 ImageID 重采样 2,000 次，种子 `20261227`。

| 模型 | 原分数 | 正仿射并同步单位 | 正仿射，原预算与动作域 |
|---|---:|---:|---:|
| ViT-B/32 | 134/2,791 | 134/2,791 | 2/3,000 |
| RN50 | 101/2,852 | 101/2,852 | 0/3,000 |
| SigLIP | 18/166 | 18/166 | 32/3,000 |

### 非线性映射与共同支持

从源记录复核 ViT 固定查询 `τ=.20` 的干净跨拟合、原生 sigmoid、余弦仿射、Platt，依次为 `134/2,791`、`0/3,000`、`0/3,000`、`3/3,000`。干净跨拟合是分数标准化后取 sigmoid；Platt 在其他折用显式人工正负标签拟合。在等覆盖诊断中，Platt 的 τ 取 `0.0775692427`，得到 `107/2,791`。两组 D 交集为 **2,712**，**79** 张进、**79** 张出；交集中 56 个事件消失，60 个保持，42 个新增。共同 D 差值 −0.52 个百分点，配对 95% 区间 −1.21 至 +0.19。按各自 D 计算的差值区间为 −1.72 至 −0.23 个百分点，对应不同条件人群。

固定 `τ=.20` 的共同 D 中，134 个事件消失、0 个保持、1 个新增。另有 2 个事件来自 209 张新进入 D 的图。每类至多两条按预设 ImageID 哈希选择，输出最有利的 0/1 编辑下最紧路径、端点分数、路径容差、余量、冲突和分量。例如等覆盖消失样本 `2551daa537c23108` 中，`/m/0463sg → /m/02_n6y` 的预算余量从 −0.01797 变为 +0.01043，联合 L0 从 2 变为 1。 [配对转移及路径证据](evidence/replay-nonlinear.json)

## 2. 真实反例与候选留出

在 `58fcde91e7cb4315`、ViT、τ=.15 上，top-8 与阈值规则选出同一个有序查询束。按图、模型、预算与 MID 去重后只计一次。独立逆向传播穷尽 256 个释放子集；大小 0、1、2 的 37 个子集全不可行，56 个大小为 3 的子集恰有一个可行。其释放 MID 为 `/m/02_n6y`、`/m/017ftj`、`/m/0m53l`。Greedy 第二步优先处理较大的 `/m/02w3_ws → /m/02_n6y` 冲突并释放 `/m/02w3_ws`，但后续约束仍迫使它释放 `/m/02_n6y`。复放保留每步选择和每个不可行子集的反证。NEXT-003/004 主 top-4 的 `15,816/15,816` 可行状态无贪心劣解，直接复用该观察。 [中文案例图](figures/greedy-counterexample-zh.pdf) · [逐步回放](evidence/replay-replay.json) · [全部子集证据](evidence/replay-replay-subsets.jsonl.gz)

Open Images V4 官方 test 用于评测候选，未用过的 validation 用于独立拟合候选。按 verified positive 的最小根 MID 及无正标签层分层，各层至少 1 张，余量按 Hamilton 分配，层内用冻结的 ImageID 哈希顺序。同层替补。两个新集合彼此及相对旧 3,000 图均做 ImageID、SHA-256 与联合 `pHash64≤6`、`dHash64≤10` 过滤。

| 用途 | 元数据总数 | 通过像素审核且未评分 | 需替补 | 人工标签正／负 |
|---|---:|---:|---:|---:|
| 官方 test 评测候选，90 层 | 125,436 | 3,000 | 28 个像素不可取或不合格，1 个近重复 | 10,186／5,275 |
| 官方 validation 拟合候选，89 层 | 41,620 | 1,000 | 先排除旧 3,000 个 ID，再替补 2 张 | 3,403／1,642 |

唯一近哈希拒绝对是高度相似的皮卡目录构图，细节不同，人工未能确认同一底片。按冻结规则保守排除并保留为潜在误判。二次审核重算了 7,000 张图的指纹，并验证 19,998,000 个相关图对。接受集中没有触发门禁的重复。未取图池只算元数据通过。两组候选均未运行模型、未调参、未查看 K。旧抽样已接触 validation 元数据；模型预训练重合未知，感知哈希不能覆盖所有裁切或重用。 [评测清单](evidence/holdout-full-test-manifest.csv) · [拟合清单](evidence/holdout-full-validation-manifest.csv) · [审核和替补记录](evidence/holdout-full-summary.json) · [独立复核](evidence/holdout-full-independent-audit.json) · [Open Images V4](https://storage.googleapis.com/openimages/web/download_v4.html) · [CVDF 图片渠道](https://github.com/cvdfoundation/open-images-dataset)

## 3. AST 特征与 FSD50K 开发探索

在 NEXT-004 同样的 16 条片段上核对原始采样率、PCM16 单声道、除以 32768 的振幅、16 kHz 重采样、128 mel bin、1024 帧右填充／截断及官方均值、标准差。装入与 Torch 匹配的 TorchAudio 2.9.1+cu128。Transformer 的 Kaldi 分支和直接参考 fbank 的特征、logits 最大差均为 0。警告来自 NumPy 回退的第 3 个零基 mel 列全零。NumPy 与 TorchAudio 间的 logits 最大差为 `3.05e-5`，回放旧 NumPy logits 的最大差为 `1.15e-5`。开发实验采用 TorchAudio 分支。 [16 条前端证据](evidence/audio-retry-frontend.json) · [官方 AST 处理器说明](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/audio-spectrogram-transformer)

实际审核了 527 维监督模型轴。192 个 MID 与官方 AudioSet 索引及 AST 输出一致；8 个缺列排除。直接诱导图有 136 条原生父→子边、5 个多父节点、58 个弱分量、39 个孤立点，无环。边是声音类别的分类关系。开发样本只取 FSD50K train/val 中预设的 CC0 环境和拟音类别，依据 Freesound ID、归一化录音组、上传者分组及 PCM 哈希去重。拟合与分析的上传者池互斥，官方 eval 除前次 16 条前端诊断外未参与新增分析。样本偏向可明确识别的 CC0 非音乐声效，AST 的训练重合未核验。 [诱导图](evidence/audio-retry-ontology.json) · [FSD50K 发布数据](https://doi.org/10.5281/zenodo.4060432) · [AST 官方权重](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593)

Zenodo 首轮出现 HTTP 429 和截断，保留日志。恢复后用同一来源与冻结候选池，复用已核验文件，限制请求频率、遵循 Retry-After，逐段验证 HTTP 206、Content-Range、CRC 与字节 SHA-256。 [首轮失败日志](logs/audio-first-attempt.log) · [限速重试日志](logs/audio-retry.log)

实跑完成 **100 条独立拟合**与 **300 条分析**片段，分别来自 66 和 235 个互斥上传者组。两组在 clip ID、PCM SHA-256、录音家族和上传者上均无交集。拟合子集的原始 logits pooled 均值为 −8.7723、标准差为 1.9473，标准化 sigmoid 仅由这 100 条拟合。首轮失败后复用 66 条已校验 WAV；恢复轨的 12 次传输截断均成功重试，另有两条候选因重复 PCM 或分组上限淘汰。完整恢复运行约 741 秒。 [拟合媒体回执](evidence/audio-retry-fit-media.json) · [分析媒体回执](evidence/audio-retry-analysis-media.json)

固定 native 查询、τ=.20 的条件率如下。每格 `N=300`。每种映射的 own 和 fixed 在本批选出相同排序，逐图求解去重后共 **5,400 次**，54 条独立枚举无差异。肯定标注覆盖按已发布的正标签计算；例如 k=4 有 373/1,200 个查询单元是已发布的正标签，未发布的单元未当作负例。

| k | AST 原生 sigmoid，K/D | 拟合子集标准化 sigmoid，K/D |
|---|---:|---:|
| 1 | 0/288 | 0/246 |
| 4 | 6/262 | 2/241 |
| 8 | 6/262 | 13/241 |

k=4 的共同 D 有 214 条，其中标准化在 3 条上消除原隐藏事件、在 2 条上新增。共同 D 差值 −0.47 个百分点，配对 95% 区间 −2.70 至 +1.52 个百分点。不同 k 下变化方向不一致，结论限于本开发样本。`D=0` 时汇总记不可估。 [音频逐格表](evidence/audio-cells.csv) · [配对统计](evidence/audio-paired.json) · [音频图](figures/audio-development-pilot.pdf) · [总回执与独立检查](evidence/audio-retry-summary.json)

## 复现

完整输出位于 `E:/QARC-Research-Assets/QARC-NEXT-005`。协议记录 UTC 时间、任务提交、哈希及停止规则。逐图记录的 `i/q` 对应原 ImageID 顺序和零基 MID 轴；仿射新组的 `a2` 除以 `4×27487790694400` 得到物理 A 半径。原始媒体、权重和分数矩阵留在数据盘。正式 v2 和正式 M6 待签核。 [资产与代码索引](evidence/artifact-index.json)

在独立仓库根目录使用 PowerShell 7。选择新输出目录。旧分数和协议均从已校验资产读取，外部元数据更改会触发哈希门禁。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$data = 'E:/QARC-Research-Assets/public-rebuild-v1'
$n3 = 'E:/QARC-Research-Assets/QARC-NEXT-003'
$n4 = 'E:/QARC-Research-Assets/QARC-NEXT-004'
$out = 'E:/QARC-Research-Assets/QARC-NEXT-005-replay'
$run = 'runs/QARC-NEXT-005'
$py = "$data/.venv/Scripts/python.exe"
New-Item -ItemType Directory -Force "$out/input" | Out-Null
$base = 'https://storage.googleapis.com/openimages/2018_04/test'
foreach ($file in 'test-images-with-rotation.csv','test-annotations-human-imagelabels-boxable.csv') {
    curl.exe --fail --location --max-time 160 "$base/$file" --output "$out/input/$file"
}
& $py -B -X utf8 "$run/holdout.py" --data $data --assets $out --out "$out/holdout-smoke" --smoke
& $py -B -X utf8 "$run/holdout.py" --data $data --assets $out --out "$out/holdout-full"
& $py -B -X utf8 "$run/audit_holdout.py" --data $data --assets $out
& $py -B -X utf8 "$run/scale.py" --data $data --n3 $n3 --n4 $n4 --out "$out/scale-smoke" --smoke
& $py -B -X utf8 "$run/scale.py" --data $data --n3 $n3 --n4 $n4 --out "$out/scale-full"
& $py -B -X utf8 "$run/replay.py" --data $data --n3 $n3 --n4 $n4 --out "$out/replay"
& $py -m pip install --index-url https://download.pytorch.org/whl/cu128 --target "$out/overlay" --no-deps torchaudio==2.9.1+cu128
$env:PYTHONPATH = "$out/overlay;$n3/packages"
& $py -B -X utf8 "$run/audio.py" --n4 $n4 --out "$out/audio-retry"
& $py -B -X utf8 "$run/publish.py" --scratch $out --evidence "$out/evidence" --figures "$out/figures"
& $py -B -X utf8 "$run/verify_delivery.py" --scratch $out --evidence "$out/evidence"
```

复用同一轮已核验音频时，`audio.py --cache` 可指向之前的输出目录，只重用 SHA-256 通过的 WAV。两次回放的序列化故障保留在日志中，最终证据通过发布检查。原作者仓库全程只读。
