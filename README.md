# QARC-MAKE 独立研究工作区

本仓库属于后续研究团队，用于交接调研、审计、实验协议、执行记录和可复验结果。原作者仓库 [Deep-FlowQuiet/CASM](https://github.com/Deep-FlowQuiet/CASM) 作为只读上游参考。不要把我们的新文件推送到上游，也不要把旧 CASM 知识追踪项目混入 QARC/MAKE。

## 当前任务入口

[LONG-002 多种子与独立层级验证](tasks/QARC-LONG-002.md) · [种子与参数模板](tasks/QARC-LONG-002-design.json)。包含 NEXT-018 的原始边证明任务，执行状态以实际回执为准。

[中文核心工作稿](paper/QARC-core-017-zh.md) · [NEXT-017 内部初稿整合与证据核验](tasks/QARC-NEXT-017.md)。已整合[中文初稿](paper/internal-v1/README.md)及 [PDF](paper/internal-v1/QARC-017-zh.pdf)，尚未外部签核。

[初稿二读意见](reviews/NEXT-017-second-read.md) · [NEXT-018 原边验证与修订任务](tasks/QARC-NEXT-018.md)

[投稿前内部评审](reviews/QARC-pre-submission-016.md) · [NEXT-016 关键核验](tasks/QARC-NEXT-016.md)。[NEXT-016 中文总报告](runs/QARC-NEXT-016/README.md) · [数学推导](runs/QARC-NEXT-016/数学核验.md) · [实证与图表](runs/QARC-NEXT-016/实验结果.md) · [勘误](runs/QARC-NEXT-016/正文勘误.md) · [文献对照](runs/QARC-NEXT-016/创新性对照.md)。

[NEXT-016 补充审查与图表](runs/QARC-NEXT-016/followup/README.md) · [可公开复核的证明与命令](runs/QARC-NEXT-016/followup/RUN.md)。合格分母引理在限定条件下成立。两种 Open Images 层级中，每次只选一棵固定单父森林，至少分别损失 30/2,501 和 33/1,200 条原阳性。单个阳性仍能分别保留。建议限定主张后启动内部初稿，正式送审仍需勘误和独立签核。

前次交付为 [NEXT-015 M5 真数据盲覆盖检查](runs/QARC-NEXT-015/README.md)。在 3,907 张此前未进入 COCO M5 的图像上，SigLIP 与 RN50 的全策略共同保留标签均为零，依预设条件停止该队列的补标。

最新补充为 [NEXT-014 M5 共同掩码可估性诊断](runs/QARC-NEXT-014/README.md)，从真实撤回记录定位了共同标签在哪一步消失，并给出标注前的覆盖检查。

最新交付为 [NEXT-013 公开证据复现补齐](runs/QARC-NEXT-013/README.md)，可用公开归档逐条解码 LONG-001 的最优编辑集合，并独立复核音频删边与 M5 共同掩码。

历史任务 [LONG-001 无人值守长任务](tasks/QARC-LONG-001.md)，执行 [NEXT-012 统一校准与音频分支敏感性](tasks/QARC-NEXT-012.md)。上一轮 [NEXT-011 独立复现与发布前审计](tasks/QARC-NEXT-011.md)。从逐样本记录重建了 203 个汇总格，复核了 13 个复用格、三模型共同图分母与 FSD50K 全部 7 个阳性，并生成 Figure 3–5。外部独立审核、共同标注性能和稿件一致性仍是待验收项。NEXT-007 继续冻结，论文合稿暂停。

- [QARC-LONG-001 执行报告](runs/QARC-LONG-001/README.md) · [验收与证据边界](runs/QARC-LONG-001/验收补记.md) · [复现与恢复](runs/QARC-LONG-001/RUN.md) · [合作者简报](runs/QARC-LONG-001/合作者简报.md)

- [QARC-NEXT-011 审计报告](runs/QARC-NEXT-011/README.md) · [验收与缺口](runs/QARC-NEXT-011/A6-release.md) · [主张证据矩阵](runs/QARC-NEXT-011/A4-claim-evidence.csv) · [复现](runs/QARC-NEXT-011/RUN.md)

- [QARC-NEXT-010 执行报告](runs/QARC-NEXT-010/README.md) · [交付校验](runs/QARC-NEXT-010/evidence/delivery.json) · [复现](runs/QARC-NEXT-010/RUN.md)

- [QARC-NEXT-009 执行报告](runs/QARC-NEXT-009/README.md) · [覆盖矩阵](runs/QARC-NEXT-009/evidence/coverage.csv) · [剩余缺口](runs/QARC-NEXT-009/缺口清单.md) — 官方监督多标签模型完成 100 图预检，核查 FSD50K 官方评测元数据并复算表 1–5 的可用证据。第二领域及全套 v2 配置仍待锁定。

- [NEXT-009 续作报告](runs/QARC-NEXT-009-followup/README.md) · [待签核配置](runs/QARC-NEXT-009-followup/candidate-configuration.json) — 三模型同图预检通过。FSD50K 已完成环境声类属边与归档元数据筛查，PadChest 备选已核实官方层级和研究访问入口。

- [QARC-NEXT-008 执行报告](runs/QARC-NEXT-008/README.md) · [任务书](tasks/QARC-NEXT-008.md) · [论文主张—证据表](runs/QARC-NEXT-008/主张与证据.md) — 完成 225 个真实事件的 M5、3,998 张 COCO-Stuff 的真实 JPEG M6 和修复基线；NEXT-007 保持冻结。

- [QARC-NEXT-007B 执行报告](runs/QARC-NEXT-007B/README.md) · [任务与验收](tasks/QARC-NEXT-007B.md) — COCO-Stuff 官方 val，1,000 图拟合与 3,998 图独立分析。ViT-B/32 和 RN50 均在预设主映射观察到隐藏事件，原生 sigmoid 各格为零。

- [QARC-NEXT-007 正式结果](runs/QARC-NEXT-007/README.md) · [任务书](tasks/QARC-NEXT-007.md) · [运行说明](runs/QARC-NEXT-007/RUN.md) — 3,000 张 Open Images 官方 test 已完成，主终点 118/2,751（4.29%），全量独立核验通过。

- [QARC-NEXT-006 执行报告](runs/QARC-NEXT-006/README.md) · [作者决策单](runs/QARC-NEXT-006/作者决策单.md) · [任务与验收](tasks/QARC-NEXT-006.md) — 已完成 1,000 张图的三模型独立拟合、旧 3,000 图演练与音频聚类复核。NEXT-006 只做演练，官方 test 正式结果另见 NEXT-007。

- [QARC-NEXT-005 执行报告](runs/QARC-NEXT-005/README.md) · [任务与验收](tasks/QARC-NEXT-005.md) — 尺度检验、真实反例、独立留出候选和音频探索。

- [QARC-NEXT-004 执行报告](runs/QARC-NEXT-004/README.md) · [任务与验收](tasks/QARC-NEXT-004.md) — 已完成校准敏感性、真实修复边界、JPEG pilot 与独立领域资产预检。

- [QARC-NEXT-003 执行报告](runs/QARC-NEXT-003/README.md) · [任务与验收](tasks/QARC-NEXT-003.md) — 已完成真实查询束、修复基线、M5 和 SigLIP 同图探索性分析。

- [QARC-NEXT-002 执行报告](runs/QARC-NEXT-002/README.md) · [任务与验收](tasks/QARC-NEXT-002.md) — 已重建 3,000 张图及两套 CLIP 干净分数。
- [NEXT_TASK.md](tasks/NEXT_TASK.md) — NEXT-001 的历史任务与完成记录。
- [QARC-NEXT-001 执行归档](runs/QARC-NEXT-001/README.md) · [最小材料移交清单](runs/QARC-NEXT-001/06_需要原作者提供的材料.md)
- [Phase 0 历史表格校订](phase0/Phase0.md) · [三张历史预览图](phase0/Figures.pdf) · [绘图脚本](phase0/build.py)
- [独立机制审计](archive/mechanism-20261225/README.md) · [九项发现](archive/mechanism-20261225/KEY_FINDINGS.md) · [Codex 审计](archive/mechanism-20261225/codex-audit/README.md) · [八阶段调研](archive/mechanism-20261225/literature/README.md)

## 状态（2026-12-27）

| 工作 | 状态 |
|---|---|
| 原作者 v1（3,000 图） | 历史冻结报告存在，逐图结果需取得并复核 |
| 独立机制审计 | 合成案例 1,375、撤回预算对照 3,540；有新反例和修补候选；COCO-Stuff 已观察到旧限幅引起的事件翻转 |
| Phase 0 | 历史汇总与三张预览重建通过，参考文献和主张映射已核对，逐图重算待冻结输入 |
| Phase 1–3 | 三套模型独立拟合与确认性流程演练已完成，COCO-Stuff 第二视觉数据验证已交付。Open Images 官方 test 单项主实验已完成，独立审计通过。其余正式扩展另行确定 |

历史归档保留原文件，链接中的上游相对路径可能需要跳转至原作者仓库。以前在上游研究分支/PR 中上传的记录仍保留，未删除、未合并。审核前不要将旧结果或合成结果当作 v2 确认性实证。

## 协作方式

ChatGPT 写任务和验收要求，本地 Codex 拉取该仓库执行；新增工作按阶段放入 `runs/<task-id>/`，在 `tasks/` 维护任务与状态，提交后回传 commit SHA、报告路径、复现命令及未完成事项。原始图像、模型权重、账号凭证与大型数据留在授权数据盘，提交元数据和可核验的结果证据。代码与结果均注明上游版本及实际运行版本。
