# QARC-NEXT-007 · 独立留出集主实验（已完成）

基准提交 c60783e80d195a5866278a510e2ebd3414ba8580。见 [作者决策单](../runs/QARC-NEXT-006/作者决策单.md)、[候选配置](../runs/QARC-NEXT-006/confirmation-candidate.json)和 [演练报告](../runs/QARC-NEXT-006/README.md)。项目实验负责人已明确同意本轮主配置及正式打分。使用 [批准配置](../runs/QARC-NEXT-007/approved.json) 与 [执行说明](../runs/QARC-NEXT-007/RUN.md)。原作者 CASM 只读。冻结 3,000 图已全部完成，主终点 K/D 为 118/2,751（4.29%），全量独立审计通过。见 [正式报告](../runs/QARC-NEXT-007/README.md) 和 [论文统计表](../runs/QARC-NEXT-007/evidence/table-main.csv)。不得将本轮称为完整 v2 验收。

## 已批准的单项决议

在已冻结且可访问、已去重的 Open Images V4 test 3000 图上，只估计给定映射和预算下的条件隐藏暴露比例。ViT-B/32 FP32，关闭 TF32，独立 validation 1000 图已拟合的标准化 sigmoid，own top-4，分数并列按 MID 字典序升序。ε=.10、τ=.20、δ_L0=1。不得在 test 拟合、替换样本或按结果调整预算。

N 为分配的 3000 张图。D 为各单查询均能在一次编辑内修复的图数，K 为 D 中联合超预算的图数。主报告 K/D，另报 D/N、K/N、联合不可行数及剔除联合不可行的结果。单查询不可行不进入 D，D 中联合不可行按无穷计入 K。D=0 不可估。未决项单列，主点估计留空，给出界限与已解分母。Wilson 区间仅作参考。不外推至全部 Open Images。旧图映射敏感性须随主结果披露。

以下为已批准的 decisions 字段。没有正式假设检验，差异阈值不适用。M5 的建议留待单独实施。此次不执行 M5、M6、独立第二领域或监督视觉验证，保留其未完成状态。

```json
{
  "primary_purpose": "prevalence_only",
  "estimand": "fixed_accessible_deduplicated_cohort",
  "joint_infeasible_policy": "inclusive_and_finite_only",
  "numerical_or_missing_policy": "unresolved_report_with_bounds",
  "comparison": "none",
  "primary_effect": "proportion",
  "minimum_meaningful_difference_pp": "not_applicable",
  "multiplicity": "one descriptive estimate, no confirmatory tests",
  "m5_primary": "deferred; proposed budget-aware withdrawal with strict sensitivity",
  "m6": "deferred",
  "second_domain": "deferred; audio development exploratory only",
  "supervised_visual": "deferred"
}
```

## 执行

1. 未批准时仅核验代码、哈希、环境、旧图夹具、候选配置和两个正式入口拒绝执行的行为。只允许读取 test 已发布 ID 和摘要。不要读取 test 像素和标签。若已完成预检只报告结果，勿重复旧实验。不允许伪造批准或移除检查。
2. 获得明确决议后，将真实批准来源、决定时间（UTC）、决议内容和范围记录在独立仓库。复制候选配置到 runs/QARC-NEXT-007/，保留原 lock、data、proposal 和空结果。仅批准内容与执行器语义一致且批准了正式打分时才启用。若要求指定比较，先另定协议和实现。首次推理前先提交并回读冻结配置、代码版本及校验摘要，保持 NEXT-006 原件不变。
3. 本机复用已核验参数和权重，按 NEXT-006 的 confirmation_gate.py、next007_score.py、next007_evaluate.py 顺序执行。使用独立输出目录。校验分数矩阵、图像与 MID 轴、精度及回执。保留失败记录，勿因结果重跑挑选。独立重算逐图计数，按 ImageID 稳定哈希抽查至少 30 张并复核全部 K 和异常项，top-4 可穷举 16 种释放子集。若发现不一致先保存证据，暂停发布主结论。
4. 在 runs/QARC-NEXT-007/ 交付配置与批准来源、输入摘要、逐图求解记录、审计、统计表、复现命令和中文报告。分清旧图演练与新图主结果。媒体、完整分数与权重留本地。只更新独立仓库，核验远端 SHA。完成后进入结果审计与写作，单独列出未覆盖的上游要求。
