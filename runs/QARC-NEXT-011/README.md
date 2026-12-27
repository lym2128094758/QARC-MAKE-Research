# QARC-NEXT-011 独立复现与科研审计

从 NEXT-010 固定归档 `291c20dccf36e61989482aaa788482236e3891e1` 开始复现，按原作者总纲 §5–7 和 v2 实验计划逐项验收。本轮交付可核验的内部审计和图表。外部复核、共同掩码 mAP 和论文全稿一致性是仍开放的发布项。 [上游总纲](https://github.com/Deep-FlowQuiet/CASM/blob/dfa52ae267cc1b1599f05e4836398f72c62e552c/paper-MAKE-E-L0/NEXT_AUTHOR_HANDOFF_20261223.md) · [v2 实验计划](https://github.com/Deep-FlowQuiet/CASM/blob/dfa52ae267cc1b1599f05e4836398f72c62e552c/paper-MAKE-E-L0/working-v2/Experiment-Plan-v2.md) · [逐项验收](A6-release.md) · [主张证据矩阵](A4-claim-evidence.csv) · [运行说明](RUN.md)

## 从真实逐样本记录重建

- 独立复算 478,132 条 L0 和 63,639 条 L1 归档记录，203 个新表格单元的计数、比例和 Wilson 95% 区间一致。另复核 13 个复用格，检查 113 个候选格的规范键和唯一性。分别输出评估次数、图像或录音、事件和跨预算去重查询束。 [统一结果](evidence/tables-rebuilt.json) · [逐格 L0](evidence/l0-rebuilt.csv) · [唯一束](evidence/unique-bundles.csv) · [候选键](evidence/candidate-keys-normalized.csv)
- 从分数和原始边独立枚举共同图 τ=.20 的 512 个束，覆盖 own/fixed 的全部 296 个阳性记录和分层抽取的 216 个其余记录。核对最优值、归档修改集是否为最优、每个单点最优和反链性质。音频 219 组 × 3 个预算的 657 个主束全部用同一独立方法复核。 [视觉分层记录](evidence/denominator-diagnosis.json) · [音频结果](evidence/audio-positive-audit.json)
- 检查全部 46,567 个有限 L1 证书区间、17,072 个联合不可行和 254,556 个单点状态。证书在整数网格上的最大原始解残差与认证上下界 gap 均为 0，最小下界为 0。6,430 个路径对偶证书需要保守端点校正，校正前最大驻点误差为 2 个整数单位。另以原始边全图 LP 对照 945 个联合结果，最大有限值误差 1.67×10⁻¹⁶。219 个联合有限且有单点不可行的 anti4 特殊记录用 1,095 次全图 LP 复核通过。从原始边补算 27,000 个独立拟合 L0 记录及 127,278 个 L1 阈值评估的拓扑和反链区间。 [L1 证书](evidence/l1-certificate-audit.json) · [anti4](evidence/anti4-special-audit.json) · [补充拓扑](evidence/topology-antichain.csv)
- 表 5 的删边从档案重建 27,000 行和 9 个格，检查预设 10%/20% 嵌套删边清单、各自的分母和配对区间，并以原始边重解 900 个束。ViT 在 τ=.20 由 121/2,795 变为 102/2,806 和 77/2,819。这是指定层级和删边种子的消融。 [删边复核](evidence/ablation-replay.json)

## SigLIP 分母与模型差异

共同图 τ=.20，N 为 3,000 张开发图，D 为所有单点修复均在预算内的查询束数，K 为其中联合修复超预算或不可行的束数。固定查询采用 ViT 的 top-4。 [结果表](evidence/l0-rebuilt.csv)

| 模型 | D/N | 自身查询 K/D | 自身查询 K/N | 固定查询 K/D | 固定查询 K/N |
|---|---:|---:|---:|---:|---:|
| ViT-B/32 | 2,795/3,000（93.17%） | 121/2,795（4.33%） | 121/3,000（4.03%） | 121/2,795（4.33%） | 121/3,000（4.03%） |
| SigLIP | 174/3,000（5.80%） | 28/174（16.09%） | 28/3,000（0.93%） | 19/174（10.92%） | 19/3,000（0.63%） |
| ResNet-101 | 2,431/3,000（81.03%） | 4/2,431（0.16%） | 4/3,000（0.13%） | 3/2,431（0.12%） | 3/3,000（0.10%） |

SigLIP 的 2,826 次排除中，2,591 张图已有直接边超限，235 张仅多跳路径超限。背景约束所需半径中位数为 .273，ViT 为 .140，ResNet 为 .122。SigLIP 最常见的最坏路径为 Vehicle→Aircraft→Rocket（281 张）和 Animal→Mammal→Carnivore（279 张）。这里按每张被排除图的一条最大违约路径归类。15 折的标准差落在 1.052 至 2.941。标签轴、分数方向和折外矩均重建通过。对 490.5 万个分数独立求和产生的 26 个半格取整差异，回放了受影响图像的全部 156 个主束条件，查询、最优集合和状态一致。 [路径证据](evidence/worst-paths.csv) · [折外与背景诊断](evidence/denominator-diagnosis.json)

在本数据的统一 ε 和节点容差下，当查询束至少含三个标签，若某条路径的两端均作为背景时超限，释放束中第三个标签的单点试验仍保留该违约。全背景可行又足以让所有单点进入 L0 预算 1。穷尽共同图归档中符合大小条件的查询束验证了这项等价。相同模型、分数、图和预算的合格分母因此可跨查询族相同；小于三个标签的束另计。 [按族诊断](evidence/denominator-diagnosis.json)

冻结分数的探索性诊断保持旧图像、τ 和固定查询，使用已有的原生 sigmoid 口径后，SigLIP 的 D 从 174 变为 2,912，K 从 19 变为 4。作为单独的图范围检验，保持共同 545 节点分数逐值一致并恢复原 601 节点，SigLIP 的 D 从 174 变为 160。观察到的主要差别来自已校准分数在共同层级上的约束余量；更换分数映射可以改变可分析人群和事件。该诊断未重新拟合，原主格配置仍有效。 [固定分数敏感性](evidence/frozen-score-sensitivity.csv)

固定查询在两两共同合格图上配对比较，区间按图像重抽样 2,000 次。ViT/SigLIP 共同 D=164，K 为 3 和 19，相差 +9.76 个百分点，95% 区间 [+4.88, +14.65]。ViT/ResNet 共同 D=2,264，K 为 89 和 3，相差 −3.80 个百分点，区间 [−4.59, −3.05]。SigLIP/ResNet 共同 D=148，K 为 13 和 1，相差 −8.11 个百分点，区间 [−12.84, −3.38]。三模型共同 D=139，K 依次为 2、13、1。SigLIP 自身查询相对固定查询在 174 张图中为 +5.17 个百分点，区间 [0.00, +10.36]。共同支持证据可用于描述分数面的差异，架构贡献与训练素材贡献仍无法分离，各自 D 上的 K/D 不适用于模型排名。 [全部配对比较](evidence/paired-common.csv)

## FSD50K 阳性事件

219 个官方评测录音组的 AST top-4 在三个预算中分别为 0/209、2/213、5/218。7 个阳性来自 7 个唯一查询束、录音与上传者组，联合最少均需修改 2 个查询锚点。独立穷举定位的关键路径全部落在官方 Water→Rain→Raindrop 分支。逐条匹配官方 CC0 来源、上传者哈希与直接标注，7 例各有 1 个查询标签为直接阳性，其余未标注标签维持未知。全部 7 例和 3 个种子对照的原始音频经 AST 前向复核，最大差为 0。结果支持在锁定的 FSD50K 场景中观察到该机制，证据范围限于此声学分支。AST 原训练素材与评测录音的全量重叠未知。 [阳性路径和标注](evidence/audio-positive-audit.json) · [原始前向](evidence/forward-audio.json) · [官方数据](https://zenodo.org/records/4060432)

## M5、M6 与数据来源

- M5 复核两种撤回合同、四个策略、306 个合同实例与 16,218 个可行策略解。随机 50 次在同一查询束内先取均值，随后按图像配对。ViT 严格合同中 exact/lowest/violation/random 平均撤回分别为 2.21/3.47/2.23/3.35，另有精确法与违规优先法持平的合同。共同图的三确定性策略仅 ViT 和 SigLIP 有非空共同已知标签；四策略共同掩码已知标签为 0，宏 mAP 为 NA。JSON 附逐标签支持和覆盖率。另核对 459 个修复原始解和 153 个投影对偶，同用无撤回的修复动作空间。 [M5 核验](evidence/m5-witness-audit.json) · [掩码与指标](evidence/tables-rebuilt.json)
- M6 从 3,998 张 COCO-Stuff 的逐图结果重建真实 JPEG 和受控噪声/模糊的双查询口径。Q20 相对干净在共同合格图上为固定 +0.75 pp、own +1.30 pp；Q50 两种区间均含 0，Q90、噪声和模糊方向为负。在原始图上重编码 12 次 JPEG，编码与解码哈希均一致，使用 4:2:0、非渐进、无优化。噪声/模糊为归档回放，条件比较为探索性、未做多重性校正。 [逐条件结果](evidence/tables-rebuilt.json) · [JPEG 证据](evidence/forward-jpeg.json)
- 原始前向抽查覆盖三套视觉模型、AST 和 JPEG。ViT 用原批形回放 96 张图，抽查 6 图×64 类的最大差为 0；SigLIP 最大 logit 差为 3.34×10⁻⁵；公开监督 ResNet-101 的 3 张拟合图、3 张开发图在 5,000 维输出上最大差为 0。另扫描 Open Images V2 官方 9,011,219 条监督训练元数据，旧 3,000 图及拟合 1,000 图在 ID、原 MD5、URL 和 Flickr 照片 ID 上均无精确重合。训练近重复及其它模型完整训练清单无法核实。 [视觉前向](evidence/forward-vision.json) · [监督前向](evidence/forward-supervised.json) · [训练来源复核](evidence/training-source-replay.json)

## 图表与复现范围

| 导出 | 图注 |
|---|---|
| [Figure 3 PDF](figures/figure-3-hidden-exposure.pdf) · [PNG](figures/figure-3-hidden-exposure.png) | 各格标 K/D，D 为该格单点均可行的图像查询束或录音束数。点为条件发生率，线为双侧 Wilson 95% 区间，各面板横轴按其数据缩放。不同预算的同一束可重复出现。 |
| [Figure 4 PDF](figures/figure-4-withdrawal.pdf) · [PNG](figures/figure-4-withdrawal.png) | 按模型和阈值绘平均撤回数、保留至少一个已知标签的束占比，以及三种确定性策略的共同掩码 F1。n 为输入阳性束数。方形为严格，圆为预算内。相同估计值的点会重合。图为描述性点估计，配对 bootstrap 区间见 JSON。 |
| [Figure 5 PDF](figures/figure-5-perturbations.pdf) · [PNG](figures/figure-5-perturbations.png) | n 为干净图与相应扰动均合格的图数，点为扰动减干净的条件发生率差，线为双侧 95% 图像配对 bootstrap。JPEG 在完整队列中配对抽样并重算共同 D。噪声和模糊在共同 D 内抽样。各条件区间未做多重性校正。 |

逐页核看三张 PDF，清洁环境中两次重放的 3 个 CSV 和 6 个图形文件逐字节一致。统一 JSON 剔除计时字段后哈希一致。该验收覆盖整个归档重建、指定分数求解和已列出的原始媒体抽查。上游 v1 的原始逐样本证据、全量原始媒体独立前向、外部签核仍待完成。NEXT-007 和论文目录的 Git 树指纹维持基线值。 [A0 快照](evidence/A0.json) · [A5 二次重放](evidence/A5-clean-room.json) · [A6 剩余工作](A6-release.md)

可计量阶段的单次主要运行时间为逐束汇总 6.4 秒、独立求解与证书 22.1 秒、删边 5.3 秒、分数敏感性 7.2 秒、训练清单扫描 59.2 秒。原始前向与 JPEG 重编码合计约 61 秒，其中视觉前向使用本机 RTX 4070 Laptop GPU，其余相应复核为 CPU。主机 Ryzen 9 7845HX、可见内存 15.21 GiB、显存 8,188 MiB。没有采集全过程的峰值显存和内存用量。更改和失败证据见发布验收与日志。 [执行日志](logs/) · [复现说明](RUN.md)
