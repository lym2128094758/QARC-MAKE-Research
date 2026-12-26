# QARC-NEXT-006 · 独立拟合与正式流程演练

完成 1,000 张新 validation 图像的三模型推理、拟合及重建，并在旧 3,000 张探索图上回放正式分析流程。**新增 3,000 张官方 test 图保持未打分。**正式结果字段为空，作者决策状态为 pending。 [预登记协议](protocol.json) · [作者决策单](作者决策单.md) · [数据触达记录](evidence/input-audit.json)

## 数据与推理

独立仓库起点为 `5a6a4f2986a546592467d41e093ea272844bea7e`，延续 NEXT-005 的 `638bc28138aedc5ffd94918211e6f0ea6c1cc768`。官方 test 的历史发布清单只投影 ImageID 和 SHA-256，与拟合集及旧探索集交集均为零。抽样审核另使用 NEXT-005 已发布的 90 层配额和失败总数。推理入口仅接受冻结的 validation 路径、ID、SHA-256 和字节数。拟合标签按 ImageID、MID 连接，601,000 个单元中 3,403 个正、1,642 个显式负、595,955 个未知。旧图仅读取归档分数和标签。原作者 CASM 仅用于只读核对研究计划。 [访问门与测试](guard.py) · [输入审计](evidence/input-audit.json) · [正式入口阻断日志](logs/formal-gate-denied.log)

|模型|新图输出|全量墙钟秒|Torch 峰值分配／保留 GiB|16 图批次 vs 单图 cosine 最大差|
|---|---:|---:|---:|---:|
|ViT-B/32 FP32|1,000 × 601|11.09|0.88／1.02|2.24e−7|
|RN50 FP32|1,000 × 601|11.99|0.70／0.82|2.38e−7|
|SigLIP FP32|1,000 × 601|16.14|0.89／1.02|2.06e−7|

按冻结模板和官方预处理复用权重。CUDA 批大小 16，媒体读取和校验最多三线程，模型串行加载。每批原子保存 cosine、logits、行列键和校验回执。全量首批与 smoke 逐位一致，SigLIP 官方 forward 与因式分解的 logits 最大差 `7.63e−6`。ViT、RN50 原 CUDA 半精度的 cosine 批次误差为 `1.95e−4` 和 `2.88e−4`，均超过冻结容限 `1e−4`。在没有计算完整 CLIP 分数和事件前登记 FP32 恢复，保留原容限、模型和预处理。旧 CLIP 矩阵保留历史精度，故旧图外推含这一实现差异。 [精度偏差与修复](precision-addendum.json) · [失败日志](logs/vit-smoke-native-precision-failure.log) · [RN50 失败日志](logs/rn50-smoke-native-precision-failure.log) · [SigLIP 续跑回执](logs/siglip-resume.log)

## 独立校准

标准化对 1,000×601 的原始 cosine 全部池化，按总体方差 `ddof=0` 以 float64 归约，然后计算 `sigmoid((cos−μ)/σ)`。统计量和旧五折均对 cosine 全元素汇总，历史五折用其实现的 float32 归约。Platt 使用原生 logits，只使用 5,045 个已知标签单元。先按这些单元的总体均值和标准差标准化，再拟合非负斜率和自由截距。优化器 L-BFGS-B 使用解析梯度、平均逻辑损失和 `5e−7×斜率²`。原生 sigmoid 与 `(cos+1)/2` 为对照。三模型均收敛，参数序列化后由独立 `fsum` 和 `tanh` 重建，全部映射最大绝对差不超过 `1e−12`。 [ViT 参数](evidence/vit-parameters.json) · [RN50 参数](evidence/rn50-parameters.json) · [SigLIP 参数](evidence/siglip-parameters.json)

|模型|独立 cosine μ|独立 cosine σ|Platt 斜率|旧探索已知标签 Brier 标准化／Platt|旧探索已知标签 ECE 标准化／Platt|
|---|---:|---:|---:|---:|---:|
|ViT-B/32|0.182941|0.026985|0.607172|.21982／.20457|.11723／.01295|
|RN50|0.132011|0.027759|0.472097|.22783／.20985|.12476／.02516|
|SigLIP|−0.022857|0.025158|0.757985|.21198／.19697|.11162／.01079|

旧图已知覆盖 15,181/1,803,000，约 0.842%。新拟合集已知覆盖约 0.839%。Brier 和十等宽箱 ECE 仅解释适用的已知标签。拟合内指标随参数另存。旧探索外推与过去在旧图内五折交叉拟合分开呈现。新 Platt 的已知标签误差较低，同时改变了事件分母和分子。它依赖标签选择机制，无法由此推断实际概率的总体校准或选择正式阈值。

## 旧图探索性演练

三模型各用 own 与固定旧 ViT clean 两轨，`ε=.10`，`τ=.15/.20/.30`，`δ_L0=1`。用 `k=1` 作负对照。固定轨的 k=1 取同一 top-4 首位。主表 `D` 统计 singleton 均有限且至多一次修改，`K` 统计这些图中联合超预算或不可行。另给 N、D/N、K/N、finite-only 和转移。旧跨拟合、旧 Platt、原生、仿射的归档 k=4 状态按哈希复用，k=1 直接读取其已验证的首位 singleton。只为两套新映射做新联合求解。 [216 格 CSV](evidence/image-cells.csv) · [ViT 完整结果](evidence/vit-rehearsal.json) · [RN50 完整结果](evidence/rn50-rehearsal.json) · [SigLIP 完整结果](evidence/siglip-rehearsal.json) · [森林图](figures/old-images-map-forest.pdf)

|模型，τ=.20，own top-4|旧五折 K/D|独立标准化 K/D|独立标准化 D/N|独立标准化 K/N|独立 Platt K/D|
|---|---:|---:|---:|---:|---:|
|ViT-B/32|134/2,791|134/2,770|92.33%|4.47%|2/3,000|
|RN50|141/2,852|144/2,835|94.50%|4.80%|0/3,000|
|SigLIP|23/166|24/164|5.47%|0.80%|212/2,819|

固定旧 ViT 查询轨的新旧标准化 K/D 为 ViT 134/2,770 对 134/2,791、RN50 102/2,835 对 101/2,852、SigLIP 18/164 对 18/166。SigLIP 在独立标准化 own 的此格有 2,808 图联合不可行，其中 0 张属于条件分母 D。整体率和条件率分别陈述，低 D 时尤其如此。

ViT 主候选的 `134/2,770=4.84%`，Wilson 参考区间 4.10%–5.70%。共同 D 为 2,770，0 张新进入、21 张退出，其中退出图有 6 个旧事件。共同 D 内 7 个新增、1 个消失、127 个保持。共同 D 的差为 +0.217 个百分点，2,000 次 ImageID 配对重采样区间 +0.036 至 +0.434 个百分点，精确 McNemar `p=.0703`。各自 D 的差为 +0.036 个百分点，区间 −0.233 至 +0.290。K/N 差为 0。稀疏翻转下百分位 bootstrap 和条件精确检验可以给出不同的有限样本信号。本轮的区间与检验均为探索性，所有格保留，未做后验选格。

216 个格共汇总 648,000 次带配置的束预算评估，其中两套新映射的 k=4 联合调用为 108,000，k=1 为独立 singleton 记录衍生。配置计数包含不同映射和查询轨产生的重复束，不能当作独立图像数。三模型各仍只有 3,000 张图。去重后的局部不同查询束数为 ViT 6,000、RN50 10,102、SigLIP 10,493。所有 k=1 格为零隐藏事件。

## 统计和独立审计

- 独立逐图重汇总复核 216 个格的 N、D、K 和不可行口径。另一套按互斥状态编码、独立重建抽样次数的程序复核 180 个配对比较的 720 个区间字段，端点误差 0。合成测试覆盖空分母、重复簇、身份重叠、test 路径及 ID、错列、缺图与并列路径处理。 [统计复核](evidence/independent-summary-audit.json) · [测试日志](logs/tests.log)
- 两套新映射各按三模型、两查询轨、三预算，每格预设抽查 30 个 k=4 状态。共 1,080 个逐格检查，使用原始边反向传播独立枚举子集，并复核 singleton 和释放集合可行性。无最优值或见证差异。新映射在制定的整数格边界筛查中没有不确定记录，本轮无超时。 [ViT 审计](evidence/vit-independent-solver.json) · [RN50 审计](evidence/rn50-independent-solver.json) · [SigLIP 审计](evidence/siglip-independent-solver.json)
- 固定样本的估计对象为通过可访问性与去重筛选后的 3,000 图，给出 K/D 描述。125,436 张官方元数据抽样框存在不同比例的分层和有条件的替补。90 层的配额与实际分配一致，14 层仅采一张，历史上 28 个不可取候选及 1 个近重复被替补。可用证据不足以确定实际个体入样概率、各层可访问总体与层内方差。因此总体权重和设计区间留空。假设 D=2,700、事件率 5%，独立参考半宽约 0.82 个百分点，设计效应为 2 时约 1.17 个百分点。假设 D=750 则约 1.57 和 2.24 个百分点。 [估计对象与 60 个预设情景](evidence/design-review.json)
- 音频原报告按片段重采样，已复算 18 格的 36 个原区间。300 个片段来自 235 个上传者组。按上传者整组重采样后，固定 native、τ=.20、k=4 的共同 D 仍为 214，涉及 178 个上传者，3 个原事件消失、2 个新增。共同 D 差 −0.47 个百分点，95% 区间由片段的 −2.70 至 +1.52 变为上传者的 −2.51 至 +1.44。k=8 在共同 D 下有 12 个新增及 4 个消失，上传者区间为 0.00 至 +7.73 个百分点。两种 k 的方向不同，音频结论限于开发集合。无新增音频、音频 eval 或 AST 推理。 [音频证据](evidence/audio-cluster-review.json) · [音频图](figures/audio-uploader-sensitivity.pdf)

## 资源、复现与发布门

AMD Ryzen 9 7845HX 12 核 24 线程，15.21 GiB 内存，开始可用 3.08 GiB。RTX 4070 Laptop GPU 8,188 MiB，驱动 596.21，CUDA 12.8，Torch 2.9.1+cu128，Python 3.12.14。E 盘开始剩余 54.25 GiB，本轮本地输出约 40.8 MiB。三模型全量推理约 39.2 秒，三模型 CPU 回放分别约 9.8、10.2、9.8 秒且并行执行，独立区间复算约 5.2 秒。协议锁定到资源归档采样约 12.1 分钟，包含脚本研发、失败重试及核对。显存数为 Torch 分配器峰值；未采集整机内存峰值或能耗。绘图环境缺 Matplotlib 时复用 NEXT-003 overlay 完成导出。 [环境](evidence/environment.json) · [计时](evidence/runtime.json) · [导出首轮日志](logs/export-first-missing-matplotlib.log)

仅用已固定拟合参数与旧 3,000 图分数复跑演练，在独立仓库根目录用以下命令运行。

```powershell
pwsh -NoProfile -File runs/QARC-NEXT-006/rehearse-only.ps1
```

需检查拟合阶段或在新目录复现三个模型时，先复制本轮 `protocol.json`，对每模型依次执行 16 图 `smoke`、1,000 图 `full`。ViT／RN50 加 `--precision-recovery`，SigLIP 使用 NEXT-003 现成依赖。之后运行参数拟合、音频统计与设计汇总。

```powershell
$a = 'E:/QARC-Research-Assets'
$out = "$a/QARC-NEXT-006-reproduction"
$py = "$a/public-rebuild-v1/.venv/Scripts/python.exe"
$run = 'runs/QARC-NEXT-006'
New-Item -ItemType Directory -Path $out
Copy-Item "$run/protocol.json" $out
foreach ($m in 'vit','rn50','siglip') {
  $recovery = if ($m -eq 'siglip') { @() } else { @('--precision-recovery') }
  foreach ($mode in 'smoke','full') {
    & $py -B -X utf8 "$run/infer.py" --assets $a --out $out --model $m --mode $mode @recovery
    if ($LASTEXITCODE) { throw "Scoring stopped: $m $mode" }
  }
  & $py -B -X utf8 "$run/calibrate.py" --assets $a --out $out --model $m
}
& $py -B -X utf8 "$run/audio_review.py" --assets $a --out $out
& $py -B -X utf8 "$run/design_review.py" --out $out
& $py -B -X utf8 "$run/confirmation_gate.py"
```

原始媒体、权重和矩阵留在 `E:/QARC-Research-Assets`。模型 NPZ 及批次哈希写入推理回执。新旧映射的统计、逐图新求解、见证和日志入仓。已发布路径及 SHA-256 见 [证据索引](evidence/artifact-index.json)。本轮具备提交 NEXT-007 作者审定与预检的工程条件，实际正式运行继续关闭。NEXT-007 的打分和主终点评估入口已做本地门禁预检，其正式数据路径尚未运行。 [候选配置](confirmation-candidate.json) · [评测推理入口](next007_score.py) · [主终点入口](next007_evaluate.py)
