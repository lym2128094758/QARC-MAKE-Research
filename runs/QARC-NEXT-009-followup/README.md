# NEXT-009 续作 · 异领域准入与三模型同图预检

本轮完成三个实际检查。监督视觉已具备同图扩量的工程条件。FSD50K 通过了标注和归档元数据初筛，训练内容独立性仍不能确认。PadChest 已定位到可复查的专业层级子图，需授权数据后才能验证。总纲 §5 的跨领域配置仍待锁定，本轮正式新增评测格为 **0**。NEXT-007 正式结果与论文草稿经 Git 校验。 [本轮执行限定](scope.json) · [待签核配置](candidate-configuration.json)

## 监督视觉同图对照

重用 NEXT-009 的 100 张 Open Images 旧验证图和 ViT-B/32、SigLIP 缓存。通过官方 ResNet-101 MetaGraph 实际提取 5,000 维原始 logits，全部 500,000 个对应 sigmoid 分数与原缓存一致。三模型在同一组 **545 个 MID、491 条直接类属边**上复用同一套五折键。用各训练折的原始 logits 拟合总体均值与标准差，独立标量计算重建 15 组校准，最大差为 0。最大格点舍入误差为 4.55×10⁻¹³。

| 对照 | 结果 |
|---|---|
| L0 匹配与原始边穷举 | 100 图 × 3 模型 × 3 个 τ，共 **900** 个对照，全部通过。13 格有多个最优编辑集合。 |
| L1 证书与全图稀疏 LP | 固定前 16 图 × 3 模型 × 3 个 τ，共 **144** 个对照，全部通过。原始边和所有弱连通分量均进入参照。 |
| 层级可比性 | 在相同 545 个节点上，完整 601 节点图中本可达的 803 对，直接诱导子图保留 796 对。另 7 对经缺失中间节点才可达。后续固定共同子图时需报告这项差异。 |
| 故障处理 | 原求解器构图器对 Open Images 完整图写死 77 个弱分量，首次拒绝新子图。改用已在 COCO-Stuff 使用的通用构图器，核验子图 83 个弱分量、67 个孤立节点。原构图器与历史证据保留。 |

固定 top-4 由同图 ViT 原始余弦确定，三模型共享查询，不用本轮分数选择显著性或报告发生率优劣。独立拟合与完整主轨的校准选项在签核文件中各自保留。供应方模型前向和读取图约 9.05 秒，整个 logits 脚本 11.31 秒，矩阵校准与验证脚本 1.67 秒，全部在 CPU。 [原始分数回执](evidence/supervised-logits-receipt.json) · [逐折及图范围](evidence/vision-common-axis.json) · [逐案对照](evidence/vision-oracle-cases.json) · [失败日志](logs/vision-original-graph-rejection.log)

## FSD50K 音频准入

- 按发布方定义审查 136 条 AST 与 FSD50K 共同轴的直接边。保守保留 27 条，构成 **36 节点、9 根、深度 3、无多父**的候选图。20 条明确为上下文或非严格类属关系，例如 Door→Squeak、Ocean→Waves。43 条不在本轮环境声音范围，46 条保留待审。未跨过缺失节点新连边。 [逐边理由](evidence/audio-edge-review.csv) · [AudioSet 本体](https://github.com/audioset/ontology)
- 只读 dev 与 eval ZIP 的中央目录，不读取录音内容。两边各 40,966 与 10,231 个音频成员均对齐官方标注键。1,494 条候选中，跨 dev 同 CRC32 和未压缩大小匹配数为 0，eval 内重复签名匹配数为 0。另有 4 条显式引用 dev 的 Freesound 链接，140 条标题与 dev 相同；标题匹配仅排入复查。所有标记允许重叠。 [归档及筛选回执](evidence/audio-admission.json) · [官方数据发布](https://zenodo.org/records/4060432)
- 扫描 AudioSet 官方训练目录 **2,063,949 条**。只有 1 条候选描述包含可解析的 YouTube 视频 ID，它未出现在训练目录。这个覆盖率无法排除跨站复刻，也无法验证同录音裁剪。按环境范围、直接标注与元数据重合过滤后，留下 **444 条、220 个上传者**。每上传者最多取 1 条的候选顺序已固定，候选中能观察到 23 条保留边的直接子类正标注，220 条子队列覆盖 22 条边，标签缺省不作负例。该排序仅供预检，未分配正式评测资格。 [官方 AudioSet CSV](https://research.google.com/audioset/download.html) · [AST 训练来源](https://github.com/YuanGongND/ast/blob/31088be8a3f6ef96416145c4b8d43c81f99eba7a/README.md)

## PadChest 专业视觉候选

从原作者 Appendix A.1.1 逐条核对 **32 个所见名称和 23 条原始直接边**。其中 hydropneumothorax 分别出现在 pneumothorax 和 pleural effusion 下，是候选多父结构。另发现 `adenopathy` 在不同分支出现两个 CUI，须按发布方实际标注主键消歧。论文计数来自完整队列，含自动标注。已确认 BIMCV 正式申请入口和研究条款，同时复核 CheXzero 的公开 MIMIC-CXR 训练来源与逐标签提示打分接口。未申请访问、下载患者数据或运行医学推理。 [边表](evidence/padchest-edge-preflight.csv) · [原作者附录](https://arxiv.org/pdf/1901.07441v1#page=27) · [BIMCV 数据入口](https://bimcv.cipf.es/bimcv-projects/padchest/) · [CheXzero 代码](https://github.com/rajpurkarlab/CheXzero/tree/5c341db0fe0db2f663a2c136c7120a8b303f1d11)

## 启动条件

FSD50K 需先锁定训练来源证据标准、实际录音去重与评审后的边表，再决定是否作为第二领域。PadChest 的下一步是取得正式数据访问、固定人工标注的患者级拆分，并核验边与模型实际输出。已有 **113 个表 1 候选格**及其上限未变。监督模型若覆盖之前的 3,000 分析图和 1,000 独立拟合图，剩约 **3,900 张**需前向。 [NEXT-009 完整缺口](../QARC-NEXT-009/缺口清单.md) · [复现命令](RUN.md) · [校验日志](logs/verify.log)
