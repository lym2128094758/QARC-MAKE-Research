# A6 发布前验收

依据上游总纲 §5–7、实验计划 §1–9 和风险审计。NEXT-011 的内部复现与可发布证据已经交付。将新增结果纳入维护稿前，仍须取得外部独立复核和作者签核，并完成稿件一致性检查。 [上游总纲](https://github.com/Deep-FlowQuiet/CASM/blob/dfa52ae267cc1b1599f05e4836398f72c62e552c/paper-MAKE-E-L0/NEXT_AUTHOR_HANDOFF_20261223.md) · [v2 实验计划](https://github.com/Deep-FlowQuiet/CASM/blob/dfa52ae267cc1b1599f05e4836398f72c62e552c/paper-MAKE-E-L0/working-v2/Experiment-Plan-v2.md) · [风险审计](https://github.com/Deep-FlowQuiet/CASM/blob/dfa52ae267cc1b1599f05e4836398f72c62e552c/paper-MAKE-E-L0/Revision-Risk-Audit-zh.md)

## §5 配置与时序

| 要求 | 结论 | 证据与范围 |
|---|---|---|
| 第二数据集的真实来源、领域差异及层级体检 | 批准范围通过 | COCO-Stuff 为第二视觉数据和层级。FSD50K 为独立采集的环境音领域，入选的官方语义边、保留标准、开发和评测队列单独先锁定。219 个评测组与 100 个拟合组在录音 ID、上传者、组键、压缩文件和解码 PCM 哈希上零重合。训练素材完整重合率未知。 [预登记](../QARC-NEXT-010/audio-freeze.json) · [快照](evidence/A0.json) |
| 主查询和主要超参 | 通过 | 主 k=4，ε=.10，τ 为 .15/.20/.30，L0 δ=1，L1 δ 为 .15/.30。冻结文件记录了主终点和其它查询族。旧开发图、独立拟合、COCO、FSD50K 与 NEXT-007 正式 test 各自标识。 [视觉配置](../QARC-NEXT-010/visual-freeze.json) · [次要配置](../QARC-NEXT-010/secondary-freeze.json) |
| 主 backbone 与权重 | 通过 | ViT-B/32、SigLIP、独立监督的官方 Open Images V2 ResNet-101 均以冻结权重运行。同图三模型分数复核通过，另复现 COCO 上的 RN50 和音频 AST 归档。监督训练只验证公开的精确元数据键。 [分数归档索引](../QARC-NEXT-010/evidence/visual-run-index.json) · [训练重合核查](evidence/training-source-replay.json) |
| 五折 clean-only 和拟合评测分离 | 视觉共同图通过，范围需说明 | 视觉共同图 15 个折的锁定种子、样本键和参数独立复算，训练部分与该折评估部分分离。更早的独立拟合对照为 1,000/3,000。COCO 和 FSD50K 用各自独立拟合。监督旧图原始打分作为已授权资产准备早于视觉主配置，预登记约束适用于主分析。Git 祖先、内容哈希和本地收据可核对，无法提供独立可信时钟证明。 [快照](evidence/A0.json) · [五折](evidence/denominator-diagnosis.json) · [独立拟合](../QARC-NEXT-010/evidence/m5-fit-summary.json) |
| 环境、输入与交付 | 通过 | 审计环境为独立 Python 3.12.14。原始前向分别复用本机 CUDA 和历史 CPU 后端。v1 的上游旧环境保留为历史说明。全量媒体和权重留在本地，NEXT-007 官方 test 只核对 Git 树。 [环境与命令](RUN.md) · [哈希](evidence/A0.json) |

## §7 与表 1–5

| 验收项 | 状态 | 证据与限制 |
|---|---|---|
| 表 1 主格分子、分母、率和 Wilson 区间 | 通过 | 203 个新汇总格，另逐样本核对 13 个复用格。113 个候选的规范键唯一，含 k=1,2,4,8、阈值、随机和共享祖先/后代对照。自适应查询为可选，当前未运行。 [复用及主格](evidence/tables-rebuilt.json) · [覆盖键](evidence/candidate-keys-normalized.csv) |
| 表 2 的自然反链、anti4 和统计单位 | 通过已核对范围 | “图像/录音”“查询束”“束×预算”“事件”分列。L0/L1 均按样本/组 + 排序后的查询标签去重。纯归档重建对无反链标记的行保留 NA，另从原始层级补算历史独立拟合 L0 及全套 L1 的可比对、共享祖先/后代和反链区间。219 个特殊 anti4 全量复核，其余控制记录属于已归档历史覆盖。 [束级结果](evidence/unique-bundles.csv) · [补充拓扑](evidence/topology-verified.csv) · [anti4](evidence/anti4-special-audit.json) |
| 表 3 投影与修复基线 | 通过 | 共同动作空间下核对 greedy local、confidence-order、coherent projection 和独立 LP。报告原始可行解与投影对偶证书。未将 Strong 原方法的不同动作合同当作同口径比较。 [求解证据](evidence/m5-witness-audit.json) |
| 表 3 M5 两合同、四策略和预测性能 | 部分通过 | 撤回数和标注覆盖可报告。F1 可在三确定性策略的非空共同掩码估计。严格和预算内合同中，四策略共同掩码没有已知标签；共同标签通常缺同类正反支持，宏 mAP 为 NA。历史组及标签支持逐行列入 JSON。若要求性能结论，需在盲于方法结果的采样规则下补真实正负标注。 [支持与汇总](evidence/tables-rebuilt.json) |
| 表 4 真实退化、own/fixed、配对区间与多重性 | 通过已登记范围 | COCO JPEG Q90/Q50/Q20 以及各一个受控噪声、模糊强度。JPEG 原样本重编码已抽检。配对按图，负向和跨零区间全部保留。探索性网格未调整多重性；旧 QF 和其它强度仍是未覆盖的不同条件。对抗扰动为可选项。 [图及结果](README.md#图表与复现范围) |
| 表 5 L1 证书和删边 | 通过 | 有限证书 46,567，认证最大残差、最大对偶 gap、最小下界均为 0。两个视觉图及音频均有分数层独立 LP 检查。指定 ViT 图的 10%/20% 固定删边实验有完整逐图区间和复核。 [证书](evidence/l1-certificate-audit.json) · [删边](evidence/ablation-replay.json) |
| v2 §3 统一校准对照 | 部分通过 | 共同图五折、旧视觉的固定全局/仿射口径、独立 Platt、有条件的原生 sigmoid 对照均有实际证据。原始未变换余弦和有界仿射余弦是不同输入；缺少以一致数据、图、轨道覆盖所有关联模型的原始余弦/固定变换/五折/监督校准四路表。COCO 与 FSD 也未取得同样的全套对照，AST 的监督对照需先确定可用明确负标签。 [历史尺度检验](../QARC-NEXT-005/README.md) · [独立拟合](../QARC-NEXT-006/README.md) · [冻结分数诊断](evidence/frozen-score-sensitivity.json) |
| A0/A3/A4/A5/A6 与图表 | 内部交付通过，发布签核开放 | 有独立代码、首个差异的记录机制、证据矩阵、全部 Figure 3–5 的视觉检查和两份空目录重放。三种视觉与 AST 全量原始前向、旧 v1 原冻结逐样本复现和外部独立审核仍不在已验证集合。 [A4](A4-claim-evidence.csv) · [A5](evidence/A5-clean-room.json) · [运行分层](RUN.md) |
| START_HERE、working-v2 README、Paper-Scope、风险审计及稿件一致 | 上游范围已对照，稿件签核开放 | A0 记录六份上游文件的固定内容。源文档有关单点检验、L1、标注和 v1/v2 隔离的限制均适用于本结论。维护稿、作者信息、资助、利益声明和提交材料依本轮范围留待后续。 [A0](evidence/A0.json) |

## 本轮修复与回归证据

| 现象 | 修复与回归 |
|---|---|
| Windows checkout 把冻结音频准入清单的 LF 转为 CRLF，初次音频哈希校验停止 | 直接校验冻结 Git blob 的 SHA-256，并要求工作区仅换行归一化后逐字节一致。音频 657 个束以及用到同一资产的 L1 审计通过。保留两种指纹。 [失败日志](logs/verify-data-crlf-failure.log) · [A0](evidence/A0.json) |
| ViT FP16 抽查改用小批，初次最大余弦差 2.15×10⁻⁴，超出原设 10⁻⁴ | 恢复历史图像 16 张和文本 128 条的批形，复跑相同 6×64 抽查，最大差 0。保留失败值和原有判定阈值。 [第一次运行](evidence/forward-vision-failure.json) · [修复后](evidence/forward-vision.json) |
| 初次 JPEG 只对已落在共同 D 的图抽样，区间与历史定义有轻微差异 | 改为从完整配对队列抽样，每次重算共同分母，历史全部 JPEG CI 逐值复现。 [初次区间](evidence/rebuild-before-fixes.json) · [修复后](evidence/tables-rebuilt.json) |
| 首版配对表只报 ViT 为左侧的模型对，τ 字段曾遗漏，补字段时又继承循环末尾的预算 | 显式绑定 τ=.20，标识左右模型/查询，完整列出六项配对。复跑全套分数层审计。 [初版](evidence/paired-common-before-budget-key.csv) · [中间版](evidence/paired-common-before-key-fix.csv) · [最终版](evidence/paired-common.csv) |
| 首版统一表将缺失的反链标记当作阴性，且只输出 L0 跨预算去重口径 | 缺失标记保留为未知并给出 NA，L1 添加按组与排序标签集去重的跨预算结果。再次从两个空目录重建并校验。 [初次示例](evidence/rebuild-before-fixes.json) · [修复后](evidence/unique-bundles.csv) |

## 剩余必做与可报告主张

1. 完成发布级外部独立复核和 B5 签核，并在维护稿实际纳入数据时核对每条证据、数据范围、图注和全文一致性。上游 v1 若要作为独立复现对象，需要原 3,000 图逐样本分数、折分、冻结输入和证书；本轮已独立复现的是本仓库的归档。 [主张矩阵](A4-claim-evidence.csv)
2. 补足共同掩码的真实正负标签再检验 M5 F1/mAP 的可估性。开展 v2 统一四路校准前，分别定义原始余弦的分数域和各模型监督可用标签，对新范围做前置锁定。保留当前所有结果。 [缺失范围](A4-claim-evidence.csv)
3. 可报告在两个视觉层级和批准范围的 FSD50K 上观察到隐藏暴露、指定证书与求解抽查通过、以及查询、分母和退化差异。SigLIP 只可在已固定评分和合格人群下描述。音频只可描述 Water–Rain–Raindrop 的 7 个独立录音组。架构优劣、对全部音频类别泛化、训练未见、以及撤回策略的整体预测性能优势仍缺实证。 [结果报告](README.md)
