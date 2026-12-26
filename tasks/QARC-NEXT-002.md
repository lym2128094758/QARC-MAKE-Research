# QARC-NEXT-002 · 公开数据重建与可复用分数准备

**状态**　已完成。3,000 张 Open Images V4 验证图，以及 CLIP ViT-B/32、RN50 各一套全量干净分数和折参数，均已落盘并复核。见[执行报告、复现命令与交接](../runs/QARC-NEXT-002/README.md)。

**范围**　独立公开资产准备与基线分数生成。冻结历史复算仍待原作者资产，正式 v2 实验仍待配置签核。

## 背景与边界

NEXT-001 找到 3 个哈希匹配的元数据文件；公开 V4/V5 标签与冻结参考文件（7,012,717 字节）不一致。因此，新 cohort 不得称为精确历史复现，也不得伪造或推断旧 cohort ID。不得仅因作者历史 NPZ 缺失而停止公开资产重建。

只写入本独立仓库；本地 E:/CASM 与上游 Deep-FlowQuiet/CASM 保持只读。先读上游 AGENTS.md、START_HERE.md、交接总纲，以及 runs/QARC-NEXT-001/ 下的执行报告。复用 NEXT-001 已验证的文件与证据，检查哈希、列结构和许可；避免重复无效搜索。

## 公开数据来源

- Open Images V4 官方下载说明：https://storage.googleapis.com/openimages/web/download_v4.html
- 验证集图像元数据：https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv
- 人工图像标签：https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-human-imagelabels-boxable.csv
- 层级：https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json
- 类别描述：https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv

核对文件哈希、列、版本和许可。图像优先使用 CVDF 公开镜像 https://github.com/cvdfoundation/open-images-dataset 的 S3 路径 `validation/<ImageID>.jpg`（长边最大 1024）；也可用原始脚本中的公开 URL。开始下载前声明首选来源与回退来源，并记录差异。验证下载字节、可解码性和权利信息；只取所需 3,000 张，不下载完整数据集。

模型使用官方 OpenAI CLIP 实现 https://github.com/openai/CLIP/blob/main/clip/clip.py 的 RN50 与 ViT-B/32。核对实际权重摘要与官方 URL 中预期摘要，并尽可能对照冻结清单。

## 执行步骤

1. 在可用时将独立数据根目录设为 `E:/QARC-Research-Assets/public-rebuild-v1`。先下载并验证小批量，再构建确定性的 3,000 图 cohort。采用上游 `select_sample_3000.py`，固定上游版本 dfa52ae，随机种子 20261217。
2. 生成可审计清单：有序唯一图像 ID 与 MID、标签掩码/标注版本、来源 URL 与回退记录、图像哈希、许可信息、下载/解码失败及配额完成情况。逐项记录与冻结 cohort 的差异；缺失旧 ID 不得补造。
3. 准备独立 CUDA 环境，适配笔记本 RTX 4070 与可用存储。先验证 GPU 并完成单批推理，再用 16 张图做 smoke test。
4. 按原始 prompt 和 transform，对干净图像生成 ViT-B/32 与 RN50 分数；执行仅用干净数据的五折校准，随机种子 2027。保留原始 logits、校准分数、折分、均值/标准差、行列键及哈希，验证分数可由保存的输入重建。新 cohort 不受旧冻结哈希门槛约束。
5. 资源允许时生成完整 3,000 张干净分数，作为公开独立资产。不得宣称确认性实验结果；作者签核正式配置前不得开展正式 v2。
6. 仅用小型真实输入子集做独立求解器集成 smoke test；不得报告总体发生率或选择性指标。
7. 暂不启动完整 v2、第二领域数据集或 M6 实验。为作者配置确认后的 Phase 1（k=1,2,4,8）准备交接。保存摘要、清单键与哈希、脚本和日志于 `runs/QARC-NEXT-002/`；大型数据与权重仅保留在本地数据盘，并记录路径和哈希。不得将原始图像或权重提交 Git。

## 资源受限时

若网络或资源阻塞，记录具体失败 URL、错误与已完成的可复用进度；不要反复进行无效合成测试。交付 commit SHA、报告路径、复现命令、未完成项及资源限制。
