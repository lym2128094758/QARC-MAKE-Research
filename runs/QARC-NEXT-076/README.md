# NEXT-076　INDEPENDENT_RESEARCH_BASELINE

【真实数据观察】本轮复用了既有权重、分数和校准参数，在本地从 8 个来源组合、7 个缓存矩阵逐项重建了 **942 个整数向量**。核对原始图像后，按数据集与原始 ID 去重为 835，按完整文件 SHA-256 去重也为 835。这些仍然是筛选过的图像，不保证统计独立，不属于新确认队列。未恢复原作者历史 NPZ，未新增推理、拟合或人工票。原始标识与图像哈希的逐项关联只在本地内存中生成，公开 [manifest.json](manifest.json) 仅保存合并摘要与汇总。

## 输入、方法与许可边界

|来源|层级及模型|校准|向量|
|---|---|---|---:|
|045 历史|Open Images 601，OpenAI CLIP ViT-B/32|独立 1000 拟合|134|
|045 历史|Open Images 545 共同轴，ViT-B/32、SigLIP、监督 R101|各自五折|121、28、4|
|045 历史|COCO-Stuff 174，ViT-B/32|COCO 独立拟合|91|
|045 迁移|Open Images 601，ViT-B/32|936 拟合|81|
|050 预检、自然与富集|Open Images 601，ViT-B/32|936 拟合|452|
|050 预检、自然与富集|COCO-Stuff 174，ViT-B/32|COCO 独立拟合|31|

来源见 [Open Images](https://storage.googleapis.com/openimages/web/download_v4.html)、[COCO](https://cocodataset.org/#termsofuse)、[COCO-Stuff](https://github.com/nightrome/cocostuff)、[OpenAI CLIP](https://github.com/openai/CLIP)、[SigLIP 固定修订](https://huggingface.co/google/siglip-base-patch16-224/tree/7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed)、[监督权重来源及轴映射](../QARC-NEXT-009/evidence/supervised-assets.json)。历史抽取见 034/actions.py、045/extract.py，050 采集与去重规则见 050/PLAN.json，使用其历史 pilot、A、B 三组，不改变入组。旧验证与迁移数据只作探索。未读取 NEXT-007 官方测试记录。单独的 007B 是 COCO 分支。未公开任何媒体、权重或私人身份连接。WordNet 和音频未在本批 942 向量中出现，未将它们计入验证。现有两套视觉层级已出现风险分界，不再仅为样本量重复生成 RN50 或退化矩阵。

[baseline.py](baseline.py) 依数据轴标识顺序重排缓存分数。共同图用 logits 与索引中图像对应的折参数，其他用 cosine 和各自的中心与尺度。取 sigmoid 再四舍六入五成双至 $2^{-40}$ 网格，乘 25 成整数。逐向量对照 contracts.gz，没有容忍误差。文件摘要按二进制计算，JSON、CSV 先将 CRLF 规范为 LF。每组保留矩阵、标签顺序、边集 SHA-256 以及三种模型权重摘要。图像内容与标识的合并承诺按 stage、零起算行号、域、原始 ID、内容 SHA-256、分数向量摘要排序序列化后整体求 SHA-256。无新随机种子，排序与枚举均确定；前序采样规则见已归档协议。按 [075/vectors.csv](../QARC-NEXT-075/vectors.csv) 的 ref 引用输入，不重新识别图像。

## 两层复现

1. 无需本地图片或大型依赖，运行 python -I -B runs/QARC-NEXT-075/verify.py 核查 7,536 条结果及独立证书。所需输入为 045、050 各自的 graphs.json、contracts.gz，051 的 045-marginal.csv 和 050-marginal.csv，066 的 result.json，以及本轮 075 目录。
2. 本地持有授权缓存时，将 QARC_ASSETS 指向资产盘。用 Python 3.12.14、NumPy 2.5.5、SciPy 1.18.1 运行 python -B runs/QARC-NEXT-076/baseline.py --check。全矩阵复核通过，见 [严格回执](strict.log)。不提供媒体或模型的自动外发路径。缺少资产时不能把第一层当成图像身份核验。

【研究限制】使用 Python 3.14.5、NumPy 2.4.6、SciPy 1.17.1 时严格校验在 045-404 失败。用 --diagnose 扫描全部队列，确认仅一个坐标差 25 个整数单位，即 $2^{-40}$，两种 k 的查询排序与每个 R 对应的最低预算编辑见证均相同。未修改旧向量或放宽严格断言。见 [诊断输出](drift.log)。计数不足以指认导因是具体某个数学库。

## 后续准入

本轮未启动新确认试验。未来独立采集若获许可，须在任何结局读取前另行冻结假设、目标总体及入组方案、主要终点、比较策略、重复图像聚类单位、参数、排除和停止规则，将训练、校准、开发、确认按实体与近重复组隔离。已读队列不能重新标成确认队列。下一优先级是验证真实业务约束下的损失与信息顺序，不能以理论最大差直接代表真实准确率。
