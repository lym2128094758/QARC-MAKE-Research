# QARC-NEXT-004 · 校准、修复边界与压缩探索

本轮完成三个模型的四种校准映射、两条查询轨和三个固定预算，共 **216,000 个账面评估**，其中 **45,000 个**同输入结果从 NEXT-003 校验后复用。另有 **72,000 个**等覆盖预算诊断。修复边界新增 **107,997 个** top-8／对照查询束–预算评估，发现 **1 张真实图、1 个查询束、2 个查询族记录**使 greedy local 使用 4 次编辑，而精确 L0 仅需 3 次。JPEG pilot 完成两个模型、300 张主样本及 6 张缩略图敏感性补样。FSD50K+AST 跑通 16 个公开声效，SONYC-UST 验证了发布方标签与原生层级。 [协议](protocol.json) · [完整资产索引](evidence/artifact-index.json)

## A. 校准影响大于排序差异

核验了三个权重、三套分数、3,000 个 ImageID、601 个 MID、五折映射及层级哈希。沿用全图 77 个弱分量、`ε=.10`、`τ=.15/.20/.30`、`δ_L0=1`、`k=4`，主参照为 NEXT-003 的干净跨拟合标准化 sigmoid。新映射写入同一格点，舍入上界为 `2^-41`，随后以整数精确检查约束。四种映射在每个模型内部都保留了全部 3,000 张图的 own top-4 集合。相同标签排序仍可对应不同的分差、修复半径和资格分母。

固定 ViT-clean 查询，`τ=.20`。每格 `N=3,000`，单元格为 `K/D`。

| 模型 | 干净跨拟合 | 原生 logits sigmoid | 余弦仿射 | 已知标签 held-out Platt |
|---|---:|---:|---:|---:|
| ViT-B/32 | 134/2,791 | 0/3,000 | 0/3,000 | 3/3,000 |
| RN50 | 101/2,852 | 0/3,000 | 0/3,000 | 1/3,000 |
| SigLIP | 18/166 | 4/2,910 | 0/3,000 | 155/2,828 |

`D` 为每个 singleton 都可用至多一次编辑修复的图数，`K` 为其中联合超预算的图数。联合不可行按无穷纳入 inclusive 口径，另报告 finite-only；全体联合不可行单列。汇总包含 `D/N`、`K/N`、`K/D`、Wilson 95%、跨预算事件与唯一图束数。配对差值使用同一套 2,000 次 ImageID 重采样，种子 `20261227`。例如 ViT 固定查询的 Platt 在共同 `D=2,791` 上少 133 个净事件，变化 −4.77 个百分点，配对区间 −5.58 至 −3.98 个百分点。SigLIP 的 Platt 在共同 `D=166` 上少 16 个净事件，另在 2,662 个新入分母的图中出现 153 个事件。共同 `D` 条件率仅描述匹配后的子群。

三模型均成功在其他四折的显式正负标签单元上拟合 pooled Platt，再评估留出折。只有 15,181/1,803,000 个单元有人工标签（10,213 正、4,968 负），未知始终屏蔽。ViT、RN50、SigLIP 的已知标签 Brier 由 `0.21939 / 0.22787 / 0.21230` 变为 `0.20494 / 0.21030 / 0.19723`，10 等宽箱 ECE 由 `0.11529 / 0.12598 / 0.11317` 变为 `0.01375 / 0.02340 / 0.01120`。这些分数描述已知标签掩码；余弦仿射只是有界分数，供尺度对照。

等覆盖诊断取达到本模型跨拟合 `τ=.20` 的 `D` 所需最小 τ。对 k=4，每对端点至少存在一个与两端都不同的 singleton；因此所有 singleton 通过等价于每个正路径差至多 `2τ`。ViT Platt 在 `τ≈.077569` 恢复 `D=2,791`，得到 `107/2,791`，跨拟合仍为 `134/2,791`。若 `τ=0` 已超过目标，则保留超额并如实报告。固定预算结论优先。16 图 smoke 先行，新增格共做 810 条独立枚举与 A 半径复核，差异 0。 [校准图](figures/calibration-fixed-queries.pdf) · [逐格 CSV](evidence/calibration-cells.csv) · [拟合、配对与分母证据](evidence/calibration-full-summary.json) · [独立检查](evidence/calibration-full-checks.json)

## A. 修复边界

NEXT-003 主 top-4 的 `15,816/15,816` 可行状态仍保留为证据，本轮没有重跑。实际新运行的是两个 CLIP 模型的 top-8、阈值、随机、反链、共享祖先与共享后代的 greedy local 和 confidence-order，同角色语义、图约束与 τ 盒。匹配最优值从哈希锁定的原始记录读取，对固定样本及所有 greedy 超额案例用独立枚举复查。`107,997` 个评估中 `94,738` 个联合可行，confidence-order 有 `15,882` 个多编辑。真实反例发生在 `58fcde91e7cb4315`，ViT、`τ=.15`；top-8 与阈值选择了同一束。Greedy 多改的 MID 为 `/m/02w3_ws`。这两个记录只能计为一个独立反例。

135 个固定案例重做全图 LP 与压缩投影对照；全图 LP 有 107 个最优、27 个不可行、1 个精确上下界未相合的 `uncertain`，区间对照没有矛盾。分数并列和第一步最大正冲突并列均未出现。基线求解中位数范围 greedy 37–57 μs、confidence-order 35–50 μs。输入和图准备 0.24 秒，整轮 30.75 秒。L1 投影单列目标及状态，不把编辑数当作其最优目标。 [逐格基线与计时](evidence/boundary-full-summary.json) · [真实反例](evidence/boundary-full-greedy-counterexamples.jsonl.gz) · [完整图 LP 审计](evidence/boundary-full-audit.json)

## B. JPEG 扰动 pilot

冻结 91 层分层 SHA-256 抽样。先每层取 1 张，余下 209 按剩余容量最大余数分配，并按 `N_h/n_h` 给设计加权比例。主样本 300 张全部来自 CVDF；六张原 cohort 缩略回退图作为 306 张非加权敏感性加样。用 Pillow `13.0.0` / libjpeg-turbo `3.2.0`，同原流程 RGB 解码、按保存像素方向，不做 EXIF 转置。一次重编码，4:2:0、非渐进、固定非 optimize，质量 `90/50/20`。16 张 smoke 的 48 个重编码像素均变化，两个模型重跑 clean 余弦误差为 0。全量 918 个重编码像素均变化，clean 重跑最大余弦差 ViT `1.63e-4`、RN50 `1.92e-4`，top-4 集合差异为 0。所有退化图复用各自原 clean fold 参数。模型推理含加载约 7.12 / 6.97 秒，CUDA 峰值分配 507.1 / 411.9 MiB。 [冻结样本](jpeg-sample.csv) · [缩略图加样门禁](jpeg-thumbnail-addendum.json) · [逐文件、像素哈希和失败](evidence/jpeg-full-image-receipts.json)

主样本 `τ=.20` 的 `K/D` 如下。每行每格的总体 `N=300`。

| 模型、查询轨 | Clean | Q90 | Q50 | Q20 |
|---|---:|---:|---:|---:|
| ViT own | 10/276 | 7/276 | 8/272 | 12/277 |
| ViT 固定 clean | 10/276 | 6/276 | 9/272 | 13/277 |
| RN50 own | 16/281 | 13/283 | 12/276 | 24/278 |
| RN50 固定 clean | 16/281 | 12/283 | 12/276 | 19/278 |

ViT 固定查询的设计加权 `K/D` 依次为 4.27%、2.74%、3.84%、5.82%。Q20 的配对差值区间包含零，且三个质量点间的条件率不保证单调。Q20 own top-4 与 clean 平均重合 ViT 3.29、RN50 3.12 个标签。新增 6 张图后，ViT 固定 Q20 为 `14/282`。全量共 14,688 个预算评估，包含两个模型、三档与 clean、两条查询轨。逐格保存 `D` 进出、共同 `D`、事件与 L0 转移、A 半径、已知标签覆盖和两档 L1 阈值判定。96 条独立枚举与 A 检查及全量落盘前的保守 L1 复核未发现差异。此 pilot 只涉及同一图像集的本地 JPEG 压缩。 [JPEG 配对图](figures/jpeg-paired-pilot.pdf) · [全量统计与阈值状态](evidence/jpeg-eval-full-summary.json) · [主样本 CSV](evidence/jpeg-cells.csv)

## C. 外部领域和监督模型

| 候选 | 实际访问与标签结构 | 运行或阻塞 |
|---|---|---|
| MIMIC-CXR-JPG 2.1.0 | 官方文件 HEAD HTTP 403。14 个从报告派生的标签有正、负、不确定和未提及状态。受凭证与数据使用协议约束。 | 无患者数据下载或推理。须获授权、锁定患者划分并经临床评审 subtype 边。 [数据说明](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) · [许可](https://physionet.org/content/mimic-cxr-jpg/view-license/2.1.0/) |
| FSD50K & AudioSet ontology | Zenodo ground-truth、metadata 均 HTTP 200 且与发布方 MD5 一致。36,796/4,170/10,231 个 train/val/eval ID，无 dev/eval ID 重合。eval 中 9,093 个至少有两个发布标签，标签可含祖先传播。保留发布标签及逐声许可。官方全图 632 节点、670 边、38 个多父、1 个弱分量。按 FSD 200 个 MID 直接诱导保留 172 条原生父→子边、6 个多父、30 个弱分量、15 个孤立点，无环。整套 eval 音频约 6.26 GB。 | 只以 HTTP 206 取固定 16 条 CC0 环境/拟音片段的 ZIP 成员，验证 CRC、PCM、字节哈希，合计 12.31 MB。官方 AST 安全张量摘要相符，输出 `16×527`；192/200 个 FSD MID 与官方索引和模型标签同轴，8 个缺列保持缺失。本地特征提取回报 mel 滤波器全零警告，输出有限；训练源重合未核验。 [发布数据](https://doi.org/10.5281/zenodo.4060432) · [本体](https://github.com/audioset/ontology/tree/d417d32bf59c711abb5910fd2f76a0eb44697991) · [AST 权重及授权](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) |
| SONYC-UST 2.3 | 官方 annotations 与 taxonomy 均 HTTP 200、摘要相符。31 节点、23 条原生粗→细边、8 个弱分量，无多父、孤立点或环。6 种细类 X 标记保留为粗类已知、细类不明。train/validate/test 为 13,538/4,308/664 条唯一录音，ID 不重合；test 与 train 共享 28 个传感器。发布音频约 13.28 GB，CC BY 4.0。 | 已核对标签、划分及原始图；尚无审核通过的 checkpoint-to-taxonomy 映射，本轮止于元数据。 [官方发布](https://zenodo.org/records/3966543) · [实际拓扑及划分证据](evidence/domain-sonyc.json) |

FSD 文本 MID 与 Open Images 有 49 个同 ID 的交集，声事件和图像对象的标注语义仍分别解释。AST 是可用的监督多标签音频对照，直接使用 logits 的独立 sigmoid。ML-Decoder Open Images 官方视觉权重再次返回 HTTP 403；未找到可核验的作者镜像，9,605 列的 `idx_to_class → MID` 仍待获取。作者链接的 RAM 权重支持 HTTP 206，标签表按固定源码版本验证。与 Open Images 601 列做精确归一化字符串匹配得到 493 个候选、0 个字符串歧义、108 个缺失。RAM 使用自动和伪标签监督，字符串匹配不等同于语义审核，尚不能替代完整监督视觉轴。 [HTTP 访问](logs/external-access.log) · [RAM 探查](logs/ram-range.log) · [公开标签与映射证据](evidence/domain-domains.json) · [逐条声效存取](evidence/domain-audio-sample.json) · [模型推理实测](evidence/domain-inference.json) · [RAM 官方训练说明](https://github.com/xinyu1205/recognize-anything/tree/7cb804a8609e9f4b1a50b7f31436d2df40bb9481#-training-datasets) · [ML-Decoder 作者模型表](https://github.com/Alibaba-MIIL/ML_Decoder/blob/main/MODEL_ZOO.md)

## 主张、证据与限制

| 主张 | 可核验证据 | 限制 |
|---|---|---|
| 同排序时尺度仍可改变 D 与 K | 固定查询及哈希锁定分数的四种映射；已知标签折拟合和同图配对 | 3000 图用于配置探索，已知标签稀疏，共同 D 有选择性 |
| Greedy 在真实数据上存在非最优输出 | 同图同束两族记录，完整 DAG 独立枚举 | 一个独立反例，不能据此估计其他 DAG 或数据域的错误率 |
| JPEG 变化可以同时影响评分、分母和查询 | 实际重编码、clean 重放、固定/own 对照及同图区间 | 固定样本与本机编码器，跨档未做多重性确认 |
| 开放音频资产具备独立技术验证入口 | FSD50K 原生 MID、16 条 CC0 声效、AST 权重与亮明缺失轴 | 无正式统计，音频不是待签核临床任务，模型训练重合未核验 |

正式确认性数据须独立于本轮配置探索。主终点、撤回语义、公共掩码覆盖门槛、校准控制、正式 M6 配置和多重性策略均交作者决定。历史 v1、正式 v2 与正式 M6 均未运行，上游仓库只读。 [待签核配置及可选影响](confirmation-draft.json)

## 复现与审计路径

本轮数据盘为 `E:/QARC-Research-Assets/QARC-NEXT-004`。全量逐图 gzip、得分矩阵、JPEG 和音频位于其子目录。版本、校验和与本地定位见[资产索引](evidence/artifact-index.json)，逐图记录使用 `id` 与 NEXT-002 的零基 [MID 轴](../QARC-NEXT-002/evidence/mid-order.txt)。校准中 `t=3` 是等覆盖预算。图与表来自已运行落盘的 JSON。PowerShell 启动参数拆分、JPEG JSON 序列化问题都先在 smoke 发现并纠正，原失败日志在 [logs](logs/)。AST 特征警告与 LP `uncertain` 均保留。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$data = 'E:/QARC-Research-Assets/public-rebuild-v1'
$prev = 'E:/QARC-Research-Assets/QARC-NEXT-003'
$out = 'E:/QARC-Research-Assets/QARC-NEXT-004-replay'
$run = 'runs/QARC-NEXT-004'
$py = "$data/.venv/Scripts/python.exe"
$env:PYTHONPATH = "$prev/packages"
foreach ($stage in 'calibration','boundary') {
    & $py -B -X utf8 "$run/$stage.py" --data $data --prev $prev --out "$out/$stage-smoke" --smoke
    & $py -B -X utf8 "$run/$stage.py" --data $data --prev $prev --out "$out/$stage-full"
}
& $py -B -X utf8 "$run/jpeg.py" --data $data --out "$out/jpeg-smoke" --smoke
& $py -B -X utf8 "$run/jpeg_analysis.py" --data $data --prev $prev --pixels "$out/jpeg-smoke" --out "$out/jpeg-eval-smoke"
& $py -B -X utf8 "$run/jpeg.py" --data $data --out "$out/jpeg-full"
& $py -B -X utf8 "$run/jpeg_analysis.py" --data $data --prev $prev --pixels "$out/jpeg-full" --out "$out/jpeg-eval-full"
& "$run/fetch_external.ps1" -External "$out/external"
& $py -B -X utf8 "$run/domain.py" --external "$out/external" --data $data --out "$out/domain"
& $py -B -X utf8 "$run/sonyc.py" --external "$out/external" --out "$out/domain/sonyc.json"
& $py -B -X utf8 "$run/publish.py" --scratch $out --evidence "$out/evidence" --figures "$out/figures"
```

环境复用 [NEXT-002 依赖锁](../QARC-NEXT-002/requirements-lock.txt) 和 [NEXT-003 overlay](../QARC-NEXT-003/requirements-overlay.txt)。外部重跑只取公开元数据、公开安全张量和锁定的 CC0 声效成员；范围请求记录逐段保存。代码锁的样本哈希只能通过重新版本化后改变。
