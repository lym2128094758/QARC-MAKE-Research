# QARC-NEXT-015 M5 盲覆盖检查

按 NEXT-014 的标注前检查推进，在真实 COCO-Stuff 验证集上检查原 M5 全策略共同掩码。筛选阶段只使用队列身份和分组，排除独立拟合的 1,000 张及此前 COCO M5 用过的 91 张，保留 3,907 张。保留 cohort 与拟合及历史 M5 图像均无身份重叠。两套模型共享这批图。样本曾参与 L0 实验，本轮是 **M5 未使用样本的探索性检查**。 [冻结配置](PLAN.json) · [历史 M5 诊断](../QARC-NEXT-014/README.md)

## 实测

使用既有模型分数、官方 174 节点和 101 条边，沿用各模型自身 top-4、ε=.10、τ=.20 及历史四种撤回策略。对满足 L0 条件的图运行严格 δ=0 和预算内 δ=1 两种合同。用途是检查保留标签交集的结构覆盖。

| 模型 | 筛查 N | 合格 D | 进入 M5 的阳性 K | 严格合同确定策略共同标签单元 | 预算内合同确定策略共同标签单元 | 全策略共同标签单元 |
|---|---:|---:|---:|---:|---:|---:|
| SigLIP | 3,907 | 1,032 | 124 | 42 | 142 | 0 |
| CLIP RN50 | 3,907 | 3,840 | 67 | 26 | 78 | 0 |

两模型共 191 个阳性模型×图像条件，对应 189 张不同图像，其中 2 张在两个模型均阳性。两种合同共 382 个图像×模型×合同，覆盖 19,100 个随机输出。三种确定策略在严格合同中共保留 68 个共同标签单元，在预算内合同中共同保留 220 个单元。纳入每个图像×合同的 50 次随机输出后，四格全部降为 0。预算内的 9,550 个随机输出各自都保留了标签。 [汇总](evidence/result.json) · [独立公开核对](evidence/independent.json)

**停止此队列的补标。** 按冻结的覆盖门槛，盲标候选数为 0。全策略共同掩码的 F1 和宏 mAP 继续为 NA。这份结果可用于解释当前评估目标的覆盖限制，推及其它队列需要其自身的盲覆盖检查。下一步若要比较保留质量，应先锁定一个对撤回有明确定义的估计目标，再考虑独立真值采集。 [空候选清单](evidence/blind-candidates.json)

## 验证与追溯

- 7,814 条图像×模型筛查记录全部用原始边枚举复算 L0 和单点条件，再与既有归档逐行核对。M5 独立枚举了 12,224 个节点角色配置，核验 2,902 个可行恢复见证。标准库程序从公开脱敏掩码独立重建覆盖和交集。 [脱敏逐样本](evidence/screen.jsonl.gz) · [重建程序](verify_screen.py)
- 首轮 SigLIP 完成后，发现 NEXT-010 的 RN50 top-4 已复用 NEXT-007B，NEXT-010 的新增原始分片缺少该格。把 RN50 参照转向签名的 NEXT-007B 原始记录并回读更新配置后，两个模型的回放均通过。采用的样本、模型、映射、阈值、种子和策略保持原方案。 [首轮冻结](https://github.com/lym2128094758/QARC-MAKE-Research/commit/ee7d0bc) · [更正后的冻结记录](https://github.com/lym2128094758/QARC-MAKE-Research/commit/bda770d13a50f93326144df0dfdd22250b11f7d7) · [运行记录](evidence/run.txt)
- 两次完成的运行输出四份科学证据，哈希逐字节一致。只使用授权的本地分数与队列元数据，未读取标注真值。原始 COCO 图与分数留在本地。原作者 CASM 只读，NEXT-007 的既有结果继续冻结。

## 复现

只需归档即可重建公开汇总。

```powershell
python -I -B -X utf8 runs/QARC-NEXT-015/verify_screen.py
```

用 NEXT-011 的本地 Python 3.12 环境与授权分数可再跑整个覆盖检查。

```powershell
$Py = 'E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'
$Freeze = 'bda770d13a50f93326144df0dfdd22250b11f7d7'
$Out = 'E:/QARC-Research-Assets/QARC-NEXT-015/redo'
& $Py -I -B -X utf8 runs/QARC-NEXT-015/coverage_gate.py run --assets E:/QARC-Research-Assets --freeze $Freeze --offline-replay --out $Out
& $Py -I -B -X utf8 runs/QARC-NEXT-015/verify_screen.py --evidence $Out
```
