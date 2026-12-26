# QARC-NEXT-002 · 公开数据与干净分数重建

已在独立数据盘构建 3,000 张 Open Images V4 验证图及 601 列人工标签掩码。OpenAI CLIP ViT-B/32 和 RN50 均完成单图、16 图和 3,000 图 CUDA 推理。两个全量产物各含原始 logits、余弦相似度、五折校准分数和行列键，落盘后逐折重建的最大绝对误差均为 0。

## 数据来源与历史差异

- 使用上游 `dfa52ae267cc1b1599f05e4836398f72c62e552c` 的 `select_sample_3000.py`，种子 `20261217`。41,620 条候选按 91 个分层生成配额，包含 355 张无正标注层的入选图。91 个配额全满，3,000 个 ID 与 3,000 个图像 SHA-256 均唯一，入选 ID 顺序与第一轮候选一致。 [分层配额](evidence/strata_allocation.csv) · [有序键](evidence/cohort-keys.csv)
- 首批 16 张全从 CVDF 下载。全量 2,994 张来自 CVDF，6 张使用官方 V4 元数据的 `Thumbnail300KURL`。其中 4 张 CVDF 响应未通过 JPEG 格式检查，2 张超过 1,024 长边限制，各记录两次失败。六张回退图均通过 JPEG 解码并保留原 ImageID。实际下载保留 922,350,147 字节图像。已另行从 CVDF 和缩略图源各下载一张，按锁定清单核验字节哈希。 [逐图来源、尺寸、许可和哈希](evidence/images.csv) · [下载失败/回退](evidence/image-retries.json) · [锁定来源重取日志](logs/locked-replay-probe.log)
- 人工标签矩阵形状为 `3000 × 601`。`1` 为正标注（10,213），`0` 为显式负标注（4,968），`-1` 为未知（1,787,819）。`known` 只对显式正负为真。无正标签层含 115 张在该 MID 空间没有显式标注的图。标注按原 MID 读取，未传播祖先标签。 [cohort 摘要](evidence/cohort-summary.json) · [MID 顺序](evidence/mid-order.txt)
- V4 验证图元数据、类别和层级快照的 SHA-256 与冻结清单一致。公开 V4 人工标签为 8,792,832 字节，历史冻结清单记录为 7,012,717 字节。重跑得到的三张抽样表复核通过 NEXT-001 的公开 V4 摘要，三者均与冻结摘要不同。无法从现有证据确定和冻结 cohort 的 ID 重合度。新分数必须绑定本轮行列键和校准参数。 [来源、字段、字节数、版本和摘要](evidence/public-source.json) · [NEXT-001 历史资产审查](../QARC-NEXT-001/02_实验资产完整性清单.md)
- 全部图像的官方元数据许可字段为 CC BY 2.0。`papers/validation-images-with-rotation.full.csv` 可按 `ImageID` 补齐 `Title`、`Author`、`AuthorProfileURL` 和 `OriginalLandingURL` 以供署名。许可核对基于发布方元数据，原图许可及署名在对外再分发前应回源复核。Google 的 V4 标注按 CC BY 4.0 发布。 [Open Images V4 下载与字段定义](https://storage.googleapis.com/openimages/web/download_v4.html) · [V4 许可证](https://storage.googleapis.com/openimages/web/factsfigures_v4.html) · [CVDF 镜像](https://github.com/cvdfoundation/open-images-dataset)

## 模型、校准与运行证据

官方 OpenAI CLIP 源码锁在 `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`。权重实际 SHA-256 与官方 URL 中的预期值完全一致。历史冻结清单缺少可用于独立逐字节对照的同名权重摘要。实现选择官方 tokenizer 和 eager loader。上游历史评分脚本使用 `open_clip` tokenizer 和 TorchScript loader。两者使用同一 prompt `a photo of a {name.lower()}`、RGB、短边 224 bicubic 缩放、224 中心裁切和 CLIP 归一化。与上游 clean 评分脚本一样按保存的像素方向解码。原始旋转字段留在清单。 [官方 OpenAI CLIP 源码与权重](https://github.com/openai/CLIP/blob/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/clip.py)

原始分数保存为 `float32` 的 L2 归一化余弦值与其乘以模型 `exp(logit_scale)` 得到的 logits。五折采用升序 `ImageID`、`default_rng(2027)`，第 `k` 折取 `permutation[k::5]`，用其余四折全部干净余弦单元拟合一个均值和标准差，再对留出行应用 `sigmoid((cos−μ)/σ)`。每折 2,400 图拟合、600 图留出，两种模型各自拟合。光照、压缩等退化未加入拟合。校准映射是上游的分数标准化，不是标签监督概率校准。

| 模型 | 全量形状 | 本轮计时 | CUDA 峰值已分配显存 | 落盘重建最大误差 |
|---|---:|---:|---:|---:|
| [ViT-B/32](evidence/vit-full.json) | 3,000 × 601 | 13.28 秒 | 507.1 MiB | 0 |
| [RN50](evidence/rn50-full.json) | 3,000 × 601 | 13.79 秒 | 409.5 MiB | 0 |

计时从特征计算前至保存 NPZ 并计算其摘要，含图像 I/O 和变换，未计模型加载。环境为 Windows 11、Python 3.12.14、CUDA 12.8、Torch 2.9.1+cu128、TorchVision 0.24.1+cu128、RTX 4070 Laptop 8,188 MiB、驱动 596.21。首次启动模型时官方源码 `packaging` 依赖缺失，安装后六组推理全部成功。两模型的 smoke 与 full 在对齐的 16 图上的余弦值逐项相同。batch 1 对 batch 16 的单图最大余弦差为 `1.13e-4`（ViT）和 `1.59e-4`（RN50）。如需逐字节复核，使用已锁定的图像、环境和批量。 [独立复核](evidence/verification.json) · [CUDA 实测](logs/cuda-probe.log) · [运行日志](logs/) · [依赖锁](requirements-lock.txt)

## 真实输入求解器检查

每个模型用 16 图 smoke 分数中的零基行 0、5、10、15，按分数降序、MID 升序取 top-4。使用 NEXT-001 的 `Subcategory` 层级解析，边容差 `ε=.10`、非查询标签预算 `τ=.20`。逐例检查 A 层可行见证，以及 A 层半径预算与零编辑 L0 的等价关系。L0 枚举与匹配的状态和目标一致，由独立验证器复查最优见证或不可行性。ViT 行 5 的 L0 和 L1 均不可行。其余输入的 L1 保守区间为 `[0, 4e-10]`，状态保留 `uncertain`。这些固定行仅用于接口验收。 [逐例状态与证书](evidence/solver-smoke.json)

## 数据路径与 Phase 1 交接

本地根目录为 `E:/QARC-Research-Assets/public-rebuild-v1`。原始 JPEG 位于 `images/`，官方权重位于 `weights/`，全量矩阵位于 `predictions/vit-full/scores.npz` 与 `predictions/rn50-full/scores.npz`。模型产物的键为 `ids`、`mids`、`names`、`cos`、`logits`、`scores`、`fold_assignment`。`labels.npz` 使用分层/候选排名行序，两套全量分数使用升序图 ID；通过 `ImageID` 和 MID 联结，避免把两个文件位置相同的行假定为同图。Git 交付脚本、日志、逐图键、折分、校准参数、摘要和 smoke 结果。大型资产留在数据盘。 [本地资产字节数和 SHA-256](evidence/verification.json) · [ViT 全量折键](evidence/vit-full-rows.csv) · [RN50 全量折键](evidence/rn50-full-rows.csv)

Phase 1 扫描可直接读两套 `full` 分数，复用相同图 ID 与 MID 轴。提交确认配置时固定主模型、查询族、`k=1/2/4/8` 及主 k、`ε/τ/δ`、并列规则、统计算法和撤回语义，并锁定对六张回退图的处理。以 `verification.json` 中的摘要作为输入门禁，按 `ImageID` 配对，协议中处理未知标签。正式 v2、第二领域和 M6 未启动，冻结历史复算仍需原作者提供对应历史资产。 [Phase 1–3 实施方案](../QARC-NEXT-001/05_Phase1至3实施方案.md) · [预登记草案](../QARC-NEXT-001/preregistration.draft.json)

## 复现命令

在独立仓库根目录运行 PowerShell 7。指定一个新的输出根，确保 `E:/CASM` 只读克隆包含固定提交。`prepare.py` 也支持 `--cache` 指向 NEXT-001 的公共元数据缓存，命中时仍校验摘要。锁定清单为重跑指定本轮的确切图像字节。若公共端点已更新或撤下，使用已核验的本地副本。

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$run = 'runs/QARC-NEXT-002'
$dataRoot = 'E:/QARC-Research-Assets/public-rebuild-replay'
New-Item -ItemType Directory -Path "$dataRoot/evidence" -Force | Out-Null
python -m venv "$dataRoot/.venv"  # Python 3.12
$python = "$dataRoot/.venv/Scripts/python.exe"
& $python -m pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple -r "$run/requirements-lock.txt"
& $python -B -X utf8 "$run/prepare.py" --root $dataRoot --upstream E:/CASM --out "$dataRoot/evidence/public-source.json"
& $python -B -X utf8 "$run/cohort.py" --root $dataRoot --smoke --locked-images "$run/evidence/images.csv"
& $python -B -X utf8 "$run/cohort.py" --root $dataRoot --workers 40 --locked-images "$run/evidence/images.csv"
foreach ($mode in 'single','smoke','full') {
    $batch = if ($mode -eq 'single') { '1' } else { '16' }
    & $python -B -X utf8 "$run/score.py" --root $dataRoot --model 'ViT-B/32' --mode $mode --batch $batch --out "$dataRoot/predictions/vit-$mode"
    & $python -B -X utf8 "$run/score.py" --root $dataRoot --model RN50 --mode $mode --batch $batch --out "$dataRoot/predictions/rn50-$mode"
}
& $python -B -X utf8 "$run/check_assets.py" --root $dataRoot --out "$dataRoot/evidence"
& $python -B -X utf8 "$run/integration.py" --root $dataRoot --scores "$dataRoot/predictions/vit-smoke/scores.npz" "$dataRoot/predictions/rn50-smoke/scores.npz" --out "$dataRoot/evidence/solver-smoke.json"
```
