# 下一轮 Codex 任务 · QARC-NEXT-001

状态：已完成可执行部分，逐图复核等待冻结输入，v2 实验等待作者签核。已恢复 3 份符合冻结摘要的公开输入，实测 45 个多父节点。两版公开标注各自重跑抽样，均未复现冻结抽样哈希。Phase 0 历史汇总、预览复建和参考文献核对已完成，Phase 1–3 草案已归档。 [执行归档](../runs/QARC-NEXT-001/README.md) · [待移交材料](../runs/QARC-NEXT-001/06_需要原作者提供的材料.md)

## 输入

- 独立仓库 https://github.com/lym2128094758/QARC-MAKE-Research
- 只读上游 https://github.com/Deep-FlowQuiet/CASM
- 原作者任务以 [交接总纲](https://github.com/Deep-FlowQuiet/CASM/blob/main/paper-MAKE-E-L0/NEXT_AUTHOR_HANDOFF_20261223.md) 为准，先读 AGENTS.md、START_HERE.md、Revision-Risk-Audit-zh.md、Paper-Scope.md、working-v2/Experiment-Plan-v2.md。
- 本仓库 archive/mechanism-20261225 与 phase0/。现有本地 E:\CASM 保留完整，独立克隆 E:\QARC-MAKE-Research（如已存在先检查 remote 和工作区）。

## 执行顺序

1. 逐项核对原作者计划与现状。检查本地 E:\CASM、可访问的上游历史/分支、配置、日志、数据盘入口 QARC_WORK/QARC_VAL_DIR/QARC_PAPERS_DIR/QARC_MODEL_DIR。寻找 scores601_crossfit_1000.npz、scores601_rn50_crossfit_1020.npz、m6_jpeg_crossfit.npz、m6_noise_blur_crossfit.npz、bbox_labels_600_hierarchy.json，或等价真实文件/分片。核对实际行数、冻结 3000 图 ID、MID 映射、层级边、标注覆盖、校准折索引、参数、逐事件结果和 L1 证书。不得把 1000 / 1020 pilot 当成 3000 确认集。
2. 如材料允许，在同数据、同查询、同预算下逐图比较旧版和修正版，记录分母变化、共同支持集事件翻转、最优值、解集、不可判定原因及 L1 旧证书复核。M4/M5 两种撤回分别比较；M6 重新选取与固定干净查询两轨分开。只对确实具备输入的轨道运行；缺失项列明所需文件与重建可行性。
3. 补齐 Phase 0。区分历史 3000 图统计口径（表 2a/2b、Wilson CI、precision 探索性、A 层阈值出处、三张图）与修正版结果。核验参考文献及主张映射。已有 phase0/ 从历史 Markdown 汇总生成，图 5 仅同条件汇总率对照，尚无逐图配对检验。
4. 按原作者 Phase 1–3 制定实施配置，优先低成本扩展查询族及非 CLIP 模型，随后外部基线、第二个独立领域的真实层级数据、真实多媒体证据。核实 GPU/存储/权重与授权。主配置、撤回定义、并列规则先提交作者确认；未锁定不得启动 v2 确认性新实验。
5. 在 runs/QARC-NEXT-001/ 输出以下文件，附版本、检查命令、证据索引：
   - 01_原作者任务与当前进度对照.md
   - 02_实验资产完整性清单.md
   - 03_旧版缺陷影响评估.md
   - 04_Phase0完成情况.md
   - 05_Phase1至3实施方案.md
   - 06_需要原作者提供的材料.md

能执行的独立步骤直接执行。不可判定项给出具体原因，切勿填造数据。更新任务状态并将结果提交到本独立仓库；回报 commit SHA 与路径。不要推送到原作者仓库。
