# QARC-NEXT-009 · MAKE v2 覆盖审计与实跑预检

已按原作者总纲回到实验主线，本轮继续暂停稿件写作。核查了 NEXT-001 至 NEXT-008，完成监督视觉模型的 100 张真实图推理、FSD50K 官方 eval 元数据审查和原始证据复算。全套 v2 的第二领域与配置尚未锁定，本轮正式新增评测格为 **0**。NEXT-007 仅引用已发布统计，独立校准下的主结果仍为 **118/2,751（4.29%，Wilson 95% CI 3.59%–5.11%）**。基线冻结树及稿件在 A0 中核验。 [原作者材料与输入快照](evidence/A0.json) · [执行锁](preflight-lock.json)

## 监督视觉与第二领域

- **监督视觉模型已打通预检。** ML-Decoder 官方权重仍返回 403。EMMA 公开替代文件与其发布方 SHA-256 一致，但检查确认它是 TResNet-L 变体，9,605 个输出索引仅为数字，0 个可由发布资料对齐到主轴 MID。选用 Open Images 作者公布的 V2 ResNet-101 分类器，复用官方 MetaGraph 与同版 5,000 类顺序。本地实际推理 100 张旧验证图，生成 **100 × 5,000** 原生 sigmoid 分数，主轴匹配 **545/601 个 MID、491/557 条原始类属边**，其余 56 个 MID 和 66 条边逐项登记。545 个输出均随图像变化，491 条父子边的输出向量均不同，首图重放最大差 0。V2 训练集的 9,011,219 条元数据与旧 3,000 图、独立拟合 1,000 图按 ImageID、原图 MD5、URL 和 Flickr 照片 ID 均为零精确交集。仍缺图像级近重复核验以及 545 节点子图在模型对照中的预登记。 [官方模型](https://github.com/openimages/dataset/blob/077282972acd0ad8628f1526760ad239a38a8a97/READMEV2.md) · [轴表](evidence/supervised-axis.csv) · [推理回执](evidence/supervised-forward.json) · [训练来源审计](evidence/supervised-train-overlap.json) · [失败候选](evidence/mirror-rejection.json)
- **FSD50K 仍是候选音频扩展。** 扫描全部 **10,231** 条官方 eval 元数据，与 dev 的 ID、上传者和上传者内标题组交集均为 0。排除既往 16 个 frontend 样本和其上传者的另 109 条记录，再筛 CC0、环境声音和已对齐标签，得到 **1,494** 条候选、**572** 个上传者及 **1,407** 个标题组。候选有 4,805 个已知正标注单元，覆盖 128 个 MID。AST 轴与官方语义匹配得到 192 节点、136 条直接边、62 根、5 多父、无环，与 Open Images 轴等 MID 49 个。候选清单仍需实际录音去重、训练素材重用检查及类属语义验收。只读元数据，未访问 eval 音频。 [官方 FSD50K](https://zenodo.org/records/4060432) · [AST 发布页](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) · [完整筛查](evidence/fsd-metadata-audit.json)
- **独立专业视觉候选。** PadChest 是来自医院的真实胸片，原作者给出放射所见、诊断与解剖位置三套树。报告标签含人工和自动来源，开放页可访问。尚缺获准的实际影像划分、患者去重，以及同一公开模型和人工标注共同支持的类属边。TorchXRayVision 已发布的通用模型最多提供 18 个发现类别，且有配置纳入 PadChest 训练，不能据此假定整棵树可用或训练独立。COCO-Stuff 与上游候选 NUS-WIDE、ImageNet + WordNet、LVIS 都有跨数据集价值，范围仍是自然图像。 [PadChest 论文](https://arxiv.org/abs/1901.07441) · [BIMCV 数据入口](https://bimcv.cipf.es/bimcv-projects/padchest/) · [TorchXRayVision 训练条目](https://github.com/mlmed/torchxrayvision/blob/main/torchxrayvision/models.py) · [候选准入与工作量](缺口清单.md)

## 真实存档证据复算

| 交付 | 实际结果 |
|---|---|
| 表 1 | 统一 506 条可复用归档记录、140 条旧 τ 限幅记录、1 条正式冻结汇总。记录数含重复来源及敏感性轨，不是独立实验数。逐格附 N、D、K、三种比率及 Wilson 区间。尚有 113 个可计量候选格、9 个拓扑不可用格、1 个未定规模的异领域条目。 |
| 表 2a | 100 张旧图的 300 次 anti-4 束×预算复核。逐坐标区间与含全部 601 节点及无锚点分量的全图 LP 一致。251 格联合可行，8 格另有 singleton 不可行。243 格联合及各 singleton 均有限，其中 10 个结构阳性，等式和两正缺口判据无分歧。联合目标最大差为 2.22×10⁻¹⁶，LP 最大原始约束残差为 2.78×10⁻¹⁷。 |
| 表 2b | 复算 11 个数据集、模型、映射与查询轨组合，共 110,976 次束×预算处理。旧 Open Images ViT 五折 own top-4 有 289 个事件，来自 230 个唯一束，其中 145 个反链，反链占 63.04%［56.64%, 69.02%］。COCO-Stuff ViT 标准化有 130 个阳性唯一束，其中 78 个反链，占 60.00%［51.41%, 68.02%］。另列链、混合和束外共享祖先/后代。 |
| 表 3 | 225 张既有 M5 事件图重算共同保留的直接已知掩码。旧验证集三个确定策略在严格与预算内分别有 35（33 正/2 负）、75（69 正/6 负）个共同已知单元，三个方法的 micro F1 各为 0.971 与 0.958，micro AP 各为 0.958 与 0.944。两轨同类别有正负的数均为 0，mAP 留空。COCO 两轨共同掩码只有 17／41 个直接正例。引入每图 50 次随机策略后，两数据集共同掩码均为空。 |
| 表 4 | 编入真实 JPEG 两轨及其负结果。COCO 固定查询在 Q90、Q50、Q20 的共同 D 变化依次为 −0.342、+0.026、+0.746 个百分点，Q50 区间跨零。按扰动重选查询依次为 −0.316、+0.185、+1.305 个百分点。Open Images 300 图 pilot 单列。 |
| 表 5 | 从 18,000 个旧 top-4 联合投影状态出发，按原始边独立重算 singleton L1 分母。15,816 个可行区间重新验签，2,184 个联合不可行核对，未决 0，最大上下界间隙 0。ViT τ=.20 时 δ=.15 得 34/2,730（1.25%），δ=.30 得 11/2,791（0.39%）。同一 τ 的 L0 分母为 2,791。原始对偶站立性残差最大 1，已按变量域端点修正到保守下界。 |

[覆盖矩阵](evidence/coverage.csv) · [分轮交付索引](evidence/task-inventory.csv) · [表 2a 逐案](evidence/table2a-antichain-preflight.json) · [表 2b](evidence/table2b.csv) · [拓扑拆分](evidence/table2b-topology.csv) · [表 3 掩码](evidence/table3-common-mask.csv) · [表 4 两轨](evidence/comparison-evidence.json) · [表 5](evidence/table5-l1.csv) · [L0 图](figures/table1-l0.png) · [M5 共同掩码图](figures/table3-withdrawal.png) · [JPEG 图](figures/table4-jpeg.png)

联合可行与所有 singleton 有限是两个不同筛选条件。初版预检把后者当作前者的必然结果，8 个真实反例触发失败。保留失败日志后，表 2a 分报联合等式、singleton 对照及结构判据适用集。另修复 V2 tar 流接口和 M5 老归档中没有完整见证字段的兼容性问题。 [原始执行日志](logs/) · [复现与环境](RUN.md)

正式扩展仍需按原作者 §5 锁定异领域及轴、监督模型可比子图、采样和校准协议、主终点、撤回主定义，以及独立验收流程。两套自然图像的归档探索结果只支持当前数据与配置范围。 [缺口及剩余工作量](缺口清单.md)
