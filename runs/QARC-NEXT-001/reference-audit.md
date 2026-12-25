# 参考文献与主张映射

编号对应上游中文维护稿 `dfa52ae2` 的 §1–2 与参考文献。以下核对题名、出处和能支撑的主张，保留预印本与出版版本差异。原稿行号为该提交对应版本。

|编号|作品与核对|可支持的主张|
|---:|---|---|
|1|Bi 与 Kwok，TKDE 2015。[DOI](https://doi.org/10.1109/TKDE.2015.2441707)|层级多标签的贝叶斯决策与风险|
|2|Giunchiglia 与 Lukasiewicz，JAIR 2021。[出版社](https://doi.org/10.1613/jair.1.12850)|硬逻辑约束网络|
|3|Strong 等，预印本 v1，NeurIPS 2026 官方索引收录。引用时按选定版本的作者顺序记录。[预印本](https://arxiv.org/abs/2605.02734) · [官方索引](https://neurips.cc/Downloads/2026)|树上的层级转交投影。v1 附录 17 讨论 DAG 的 ILP 扩展，正文结果的实验范围应单列|
|4|Geifman 与 El-Yaniv，NeurIPS 2017。[论文](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)|选择性分类与风险覆盖|
|5|Kuznetsova 等，IJCV 2020。[出版社](https://doi.org/10.1007/s11263-020-01316-z)|Open Images 图像、标签和层级数据|
|6|Radford 等，ICML 2021。[PMLR](https://proceedings.mlr.press/v139/radford21a.html)|CLIP 与图文零样本推理|
|7|Chow，IEEE TIT 1970。[DOI](https://doi.org/10.1109/TIT.1970.1054406)|拒判的误差与覆盖权衡|
|8|Rousu 等，JMLR 2006。[JMLR](https://jmlr.org/papers/v7/rousu06a.html)|核方法与结构化层级多标签预测|
|9|Vens 等，Machine Learning 2008。[出版社](https://doi.org/10.1007/s10994-008-5077-3)|层级多标签决策树|
|10|Wehrmann 等，ICML 2018。[PMLR](https://proceedings.mlr.press/v80/wehrmann18a.html)|层级多标签分类网络与一致性损失|
|11|Silla 与 Freitas，DMKD 2011。[出版社](https://doi.org/10.1007/s10618-010-0175-9)|层级分类的问题设置与早期方法|
|12|Giunchiglia 与 Lukasiewicz，NeurIPS 2020。[预印本](https://arxiv.org/abs/2010.10151)|C-HMCNN 约束构造。与 [2] 的扩展版本按贡献分别引述|
|13|Guo 等，ICML 2017。[PMLR](https://proceedings.mlr.press/v70/guo17a.html)|温度缩放与现代分类网络概率校准|
|14|Hendrycks 与 Dietterich，ICLR 2019。[预印本](https://arxiv.org/abs/1903.12261)|常见图像退化基准|
|15|Dodge 与 Karam，QoMEX 2016。[预印本](https://arxiv.org/abs/1604.04004)|图像质量改变视觉预测表现|
|16|Madras 等，NeurIPS 2018。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2018/hash/09d37c08f7b129e96277388757530c72-Abstract.html)|把决策转交外部判断者及其风险|
|17|Mozannar 与 Sontag，ICML 2020。[PMLR](https://proceedings.mlr.press/v119/mozannar20b.html)|专家转交的一致性估计|
|18|Mozannar 等，AISTATS 2023。[PMLR](https://proceedings.mlr.press/v206/mozannar23a.html)|人工协作与专家转交优化|
|19|Cherti 等，CVPR 2023。[CVF](https://openaccess.thecvf.com/content/CVPR2023/papers/Cherti_Reproducible_Scaling_Laws_for_Contrastive_Language-Image_Learning_CVPR_2023_paper.pdf)|对比式图文模型与扩展规律|
|20|Chinneck，INFORMS JOC 1997。[作者版](https://www.sce.carleton.ca/faculty/chinneck/docs/UsefulSubset.pdf)|不可行约束子集的诊断|
|21|Farkas，1902。[出版社](https://doi.org/10.1515/crll.1902.124.1)|线性不等式与替代定理|
|22|Boyd 与 Vandenberghe，2004。[作者版](https://web.stanford.edu/~boyd/cvxbook/)|凸优化、Lagrange 对偶及上下界|

## 原文主张的处理

- §1 第 23 行把 [5,6,19] 用作真实产品普遍同屏展示上下级标签的依据。这些来源分别支持数据或模型。正文可把同屏行为写成本文研究设定。广泛采用的实证主张需要界面研究。
- 第 25 行依用途拆开 [4,7] 的拒判、[16–18] 的专家转交以及 [3] 的层级投影。第 29 行把 [20–22] 移至 §2.4，再用 [2,3,12,16–18] 支撑约束网络或转交。
- 第 27 行的共享父直觉例子如果用于展示条件事件，应给出可检查的分值和单项进入分母见证。第 37 行的“不改分”与第 3.5 节剩余束可再修改的数学契约分别命名。
- 摘要第 17 行的完成时态需要与真实性实验状态一致。历史结果表和本轮证据目前可以支持合成机制、历史统计口径与资产恢复结论。
- 第 57 行保留已有精确投影的归属。QARC 比较双方的约束、动作和预算。§2.4 的上下界证书按实际 LP 数值校验规则描述。
- 第 96 行的图文相似度需交代归一化或标定才能进入分数域。§2.5 的校准与退化文献用于提出实验变量和对照。书目存在和特定数学主张的充分性分别检查。

## 建议补充的 8 项引用

新增后可形成 30 条候选参考文献，最终采用由作者及文稿主张决定。

|文献|建议位置|
|---|---|
|Obozinski 等，层级概率后处理。[PubMed](https://pubmed.ncbi.nlm.nih.gov/18613950/)|§2.2 一致性投影和独立打分的后处理背景|
|Dechter、Meiri、Pearl，Temporal Constraint Networks。[DOI](https://doi.org/10.1016/0004-3702(91)90006-6)|§4 差分约束的路径闭包|
|Dilworth，A Decomposition Theorem for Partially Ordered Sets。[DOI](https://doi.org/10.2307/1969503)|§4 最大反链到匹配|
|Stout，基于违例图的 L0 保序回归。[预印本](https://arxiv.org/abs/2107.00251)|§2–4 区分已有偏序算法与 QARC 的角色和撤回问题|
|Cheung、Gleixner、Steffy，Verifying Integer Programming Results。[预印本](https://arxiv.org/abs/1611.08832)|§2.4、表 5 的独立验证边界|
|Wilson，二项比例区间。[DOI](https://doi.org/10.1080/01621459.1927.10502953)|§5 置信区间与报告单位|
|Zhai 等，Sigmoid Loss for Language Image Pre-Training。[CVF](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.pdf)|Phase 1 异构训练目标及打分尺度|
|Valmadre，Hierarchical Classification at Multiple Operating Points。[预印本](https://arxiv.org/abs/2210.10929)|§2 界定层级回退与固定展示束撤回的动作差异|
