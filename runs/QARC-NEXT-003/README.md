# QARC-NEXT-003 · 真实公开 cohort 的 Phase 1 探索性诊断

复用 NEXT-002 的 3,000 张 Open Images V4 验证图与干净校准资产，完成 ViT-B/32 和 RN50 的 **72,000 次 top-k**、**89,997 次对照查询束**预算评估，主 k=4 的 **18,000 次基线评估**，以及 **568 个 top-4 事件**的两种 M5 撤回实验。SigLIP 完成同图全量打分和 18,000 次 own/fixed 查询诊断。本轮成果用于单数据集探索，所有正式 v2 配置均待作者签核。 [汇总 JSON](evidence/diagnostic.json) · [汇总 CSV](evidence/diagnostic.csv) · [36,000 行主查询结果](evidence/top4-results.csv.gz)

## 主查询与隐藏暴露

每格 `N=3,000`。`D` 为全部 singleton L0 均在 1 次编辑内的图数，`K` 为 `D` 中联合 L0 超过 1 次编辑的图数。表中 CI 是 `K/D` 的 Wilson 95% 区间。将联合不可行计作无穷并同时报告 finite-only 口径，实际所有查询族的 `D` 内联合不可行均为 0。全部 `D/N`、`K/D`、不可行、空束、未匹配和缩略图敏感性均见汇总。

| 模型、top-4 查询 | τ=.15，K/D（95% CI） | τ=.20，K/D（95% CI） | τ=.30，K/D（95% CI） |
|---|---:|---:|---:|
| ViT-B/32 own | 112/1,745，6.42% [5.36, 7.67] | 134/2,791，4.80% [4.07, 5.66] | 43/2,999，1.43% [1.07, 1.93] |
| RN50 own | 101/2,100，4.81% [3.97, 5.81] | 141/2,852，4.94% [4.21, 5.80] | 37/3,000，1.23% [0.90, 1.70] |
| SigLIP own | 0/6，0.00% [0.00, 39.03] | 23/166，13.86% [9.41, 19.93] | 261/2,188，11.93% [10.64, 13.35] |
| SigLIP 固定 ViT 查询 | 1/6，16.67% [3.01, 56.35] | 18/166，10.84% [6.97, 16.49] | 182/2,188，8.32% [7.23, 9.55] |

- ViT top-4 的 289 个跨预算事件来自 230 个独立图像–查询束，其中 145 个为反链。RN50 为 279 个事件、223 个独立束，其中 157 个为反链。每个模型各有 9,000 次主查询束–预算评估。两个 CLIP 模型的 top-1 共 18,000 次评估，隐藏事件为 0。
- ViT 在 τ=.20 的随机束为 2/2,791，反链为 156/2,791，共享祖先为 75/2,791，共享后代为 124/2,791。top-2、top-8 和阈值束分别为 34、338 和 337 个事件，共用 `D=2,791`。两个模型的图结构对照均能匹配 k=4；阈值族出现 1 个空束，对应 3 个预算，未进入 `N`。
- 两个 CLIP 模型主 top-4 六格的新旧 `D` 和 `K` 相同。对照族检出了差异。ViT τ=.20 的共享后代族在共同 `D` 内消除 45 个旧事件。两个模型的部分 top-1 格有 `D` 新入，但保持 0 个隐藏事件。SigLIP 固定 ViT 查询在 τ=.20/.30 的共同 `D` 内消除 6/37 个旧事件。未发现规则单调性反例。旧规则是同分数、同输入的 τ 限幅语义重算，历史冻结 v1 逐图复验仍需原始资产。
- 所有配对区间用相同的 2,000 次 ImageID 聚类重采样，种子 `20261227`。τ=.20 的 RN50–ViT own 差值区间为 −0.88 至 +1.14 个百分点；共同 `D=2,683` 上为 −1.01 至 +0.96。SigLIP own 与 fixed 在同一 `D=166` 上相差 +3.01 个百分点，区间 −2.45 至 +8.38。SigLIP 在最低 τ 下只有 6 条合格图，分母差异限制了直接比较。探索性对照未作多重性校正。
- 排除 6 张 V4 缩略图后，ViT top-4 三格为 111/1,742、133/2,785、43/2,993。RN50 三格的分子保持 101、141、37。ViT top-4 在 τ=.20 有 825 次 A 层正半径由无查询锚点分量达到或并列达到。全图计算使用全部 77 个弱分量，含 63 个孤立节点。 [Figure 3](figures/figure-3-hidden-exposure.pdf) · [逐类统计与配对区间](evidence/diagnostic.json) · [实际反例与边界案例](evidence/case-examples.json)

## 修复基线与 L1 证书

3 个基线使用同一组图约束、非查询 τ 盒和可修改查询锚点，均无撤回。Greedy local 在剩余的路径约束中逐次选最大违规并释放一个可改端点。Confidence-order 逐次释放最低分锚点至可行。Coherent projection 最小化查询标签绝对分数位移之和，并单列其实际编辑数。它通过预计算路径把问题压缩到查询标签。压缩 LP 的上界由完整原始边的可行见证给出，下界按变量域对乘子残差取保守端点。有效上界 `≤δ` 证明预算内，有效下界 `>δ` 证明超限，其余为不确定。精确最优状态由上下界是否相合独立判定。

18,000 次中联合可行 15,816 次，2,184 次不可行。Greedy local 在本批全部可行 top-4 个案达到最优编辑数。Confidence-order 在 2,061 个个案使用更多编辑。L1 投影的 15,816 个可行目标上下界均相合，11 个个案的编辑数多于 L0 最小值。两种 L1 阈值均无 uncertain 或超时。逐格 solve 中位耗时为 greedy 38–42 μs、confidence 36–37 μs、projection 53–54 μs，包含见证构造。全量旧/新 L0、A 与控制诊断的实际运行约 17.8 秒、峰值工作集 147 MiB。三基线及 M5 合计约 12.9 秒、163 MiB。计时为本机观测。 [基线图](figures/baseline-repair.pdf) · [逐格结果](evidence/baselines-m5.json) · [运行回执](evidence/repair-full-runtime.json)

16 张 full 分数 smoke 先行。全量匹配在每个模型×k×τ 格至少独立枚举 30 条，合计 721 条，检查新旧联合 L0 与全图 A 精确半径，差异 0。SigLIP own top-4 另独立枚举 90 条。89 个真实主查询状态做完整图 LP/撤回枚举对照。之后从保存的原始记录重验 18,000 个投影状态和阈值、36,000 个贪心或置信度状态，以及两组各 30,104 个 M5 策略输出，失败均为 0。 [全量独立枚举日志](evidence/full-independent-audit.json) · [完整图参照](evidence/repair-full-audit.json) · [落盘证书复核](evidence/saved-witness-audit.json) · [实际失败状态示例](evidence/repair-cases.json)

## M5 严格撤回与预算内撤回

样本为两个 CLIP 模型主 top-4 的新旧隐藏事件并集，共 568 个 Model×ImageID×τ 事件。严格撤回固定全部保留查询锚点（`δ=0`），预算内撤回允许一次保留锚点编辑（`δ=1`）。撤回节点回到非查询 τ 盒。比较精确最小撤回、最低置信度、高违规和 50 次随机撤回。固定撤回集合内优先最少保留编辑，其次最小显示 L1，再按 MID 决定并列。精确策略也按该顺序选撤回集合。随机重复保留在对应图像簇内；撤回数差值的配对区间按图像重采样。

两个口径下的 568 个事件均有可行撤回。精确撤回在本批样本全部达到 `max(0, e_L0−δ)` 下界，这是本轮观察。以 ViT τ=.20 的 134 个事件为例，严格口径的平均撤回数为精确 2.20、最低置信度 3.49、高违规 2.21、随机 3.38。预算内口径依次为 1.20、1.88、1.20、1.79。精确策略至少保留一个已标注标签的覆盖率由 42.54% 变为 50.00%。

标注矩阵只有 10,213 个正单元、4,968 个显式负单元，1,787,819 个未知单元全程屏蔽。连同每图 50 次随机撤回，各方法共同保留的已标注集合在所有格均为空，联合 F1/AP 不可估。额外给出三个确定策略与原分数的共同保留掩码，逐格有 11–80 个已标注单元，报告 `.50` 阈值的 micro F1、micro AP 及仍有正负样本的类别 macro AP，及相应覆盖分母。Precision 仅作为次要诊断。 [Figure 4](figures/figure-4-withdrawal.pdf) · [M5 结果、共同标注掩码口径及配对区间](evidence/baselines-m5.json)

## SigLIP 与下一阶段配置

官方 `google/siglip-base-patch16-224` 固定 `7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`，812,672,320 字节 `safetensors` 的 SHA-256 与发布方一致。使用官方 resize/normalize、max-length padding 及 `This is a photo of {label}.`。保留余弦、包含模型 scale/bias 的原始 logits、原生 sigmoid 及跨拟合 sigmoid。缓存文本特征后计算的首批 logits 与官方 forward 的最大差为 `8.58e-6`。保存后五折重建误差为 0，折键与 ViT 完全一致。全量计时 34.27 秒，CUDA 峰值分配 909.89 MiB。第一次 smoke 因 tokenizer 缺少 protobuf 失败，安装锁定依赖后通过，保留了原日志。 [模型证据、折参数与资产哈希](evidence/siglip-full-summary.json) · [发布方权重](https://huggingface.co/google/siglip-base-patch16-224/blob/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed/model.safetensors) · [预处理与 prompt](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/siglip)

ML-Decoder Open Images 的官方监督权重端点复测 HTTP 403。官方推理使用 9,605 个独立 sigmoid 输出，类别顺序从 checkpoint 的 `idx_to_class` 读取。权重取得后需审核语义，按稳定 MID 建立公开映射并记录 601 列覆盖率和歧义。此轨停在访问和映射预检。正式 v2 仍需锁定独立第二领域、监督模型、主撤回定义、校准对照和标签覆盖门槛。原作者仓库仅供读取，正式 M6 与确认性实验均未启动。 [HTTP 回执](logs/ml-decoder-probe.log) · [官方配置](https://github.com/Alibaba-MIIL/ML_Decoder/blob/main/MODEL_ZOO.md#open-images-inference-code) · [待签核配置](confirmation-draft.json)

## 复现与原始记录

运行目录在 `E:/QARC-Research-Assets/QARC-NEXT-003`。`full/`、`siglip-checks/`、`repair-full/` 保留原始压缩分批文件、运行清单和 SHA-256。`siglip-full/scores.npz` 与模型文件留在本地数据盘。逐图原始文件的 `q/edits/legacy_edits/removed` 按 NEXT-002 的零基 MID 列序，`t` 对应 `protocol.json` 的 τ，`id` 为 ImageID。发布的主 top-4 CSV 直接写 MID，`A_twice_scaled_radius` 除以 `2×lattice_scale` 可得 A 半径。输入门禁按 ImageID/MID 核验共同轴、标签掩码与五折，并检查精确整数格点表示。20261226 的随机束按 ImageID 稳定哈希无放回抽样。 [锁定协议](protocol.json) · [原始路径、哈希与代码版本](evidence/artifact-index.json) · [输入核验](evidence/full-inputs.json) · [MID 轴](../QARC-NEXT-002/evidence/mid-order.txt) · [执行日志](logs/)

从独立仓库根目录用 PowerShell 7 运行下列命令。`$data` 指向 NEXT-002 的只读资产；`$scratch` 是新的复现目录。脚本会校验所有重用 NPZ 的 SHA-256、官方权重的发布方 SHA-256 和逐图输入哈希。重试一次实验时用独立输出目录，或让诊断脚本用输入锁匹配后续跑其原子批次。运行时计时字段随环境变化。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$data = 'E:/QARC-Research-Assets/public-rebuild-v1'
$scratch = 'E:/QARC-Research-Assets/QARC-NEXT-003-replay'
$run = 'runs/QARC-NEXT-003'
$py = "$data/.venv/Scripts/python.exe"
New-Item -ItemType Directory -Path "$scratch/siglip-model", "$scratch/evidence" -Force | Out-Null
& $py -m pip install --index-url https://pypi.org/simple --target "$scratch/packages" -r "$run/requirements-overlay.txt"
$env:PYTHONPATH = "$scratch/packages"
foreach ($mode in 'smoke','full') {
    $small = if ($mode -eq 'smoke') { @('--smoke') } else { @() }
    & $py -B -X utf8 "$run/diagnose.py" --data $data --out "$scratch/$mode" @small
    & $py -B -X utf8 "$run/diagnose.py" --data $data --out "$scratch/$mode" @small --audit
    & $py -B -X utf8 "$run/repair.py" --data $data --parent "$scratch/$mode" --out "$scratch/repair-$mode"
}
$base = 'https://huggingface.co/google/siglip-base-patch16-224/resolve/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed'
foreach ($file in 'config.json','preprocessor_config.json','special_tokens_map.json','tokenizer_config.json','tokenizer.json','spiece.model','model.safetensors') {
    curl.exe --fail --location --retry 2 --max-time 420 "$base/$file" --output "$scratch/siglip-model/$file"
}
foreach ($mode in 'smoke','full') {
    & $py -B -X utf8 "$run/siglip.py" --data $data --model "$scratch/siglip-model" --out "$scratch/siglip-$mode" --mode $mode
}
$sig = "$scratch/siglip-full/scores.npz"
& $py -B -X utf8 "$run/diagnose.py" --data $data --siglip $sig --out "$scratch/siglip-checks"
& $py -B -X utf8 "$run/diagnose.py" --data $data --siglip $sig --out "$scratch/siglip-checks" --audit
& $py -B -X utf8 "$run/verify_saved.py" --data $data --repairs "$scratch/repair-full" --out "$scratch/evidence/saved-witness-audit.json"
& $py -B -X utf8 "$run/summarize.py" --data $data --full "$scratch/full" --siglip "$scratch/siglip-checks" --repairs "$scratch/repair-full" --out "$scratch/evidence"
& $py -B -X utf8 "$run/plot.py" --evidence "$scratch/evidence" --out "$scratch/figures"
& $py -B -X utf8 "$run/export_evidence.py" --scratch $scratch --out "$scratch/evidence"
```
