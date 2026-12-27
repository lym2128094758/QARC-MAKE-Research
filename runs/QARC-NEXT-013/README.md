# QARC-NEXT-013 公开证据复现补齐

远端未发布 NEXT-012 之后的新任务书。本轮按现有授权先补齐 LONG-001 交接中已记录的公开复现缺口，并从逐样本归档独立复核音频和 M5。输入固定于独立仓库提交 `b56d5c10656028259e3dc0576d93bb0410937f94`，使用原任务的本地旧验证、拟合、COCO 和 FSD 分数。没有重新拟合、推理或求解。 [LONG-001 交接](../QARC-LONG-001/验收补记.md) · [验收结果](evidence/verification.json)

## 最优编辑标签现在可以公开解码

原公开逐样本字段 `a` 按标签索引升序排列，最优位图 `m` 则对应求解时的查询顺序。直接将两者对齐会在 **45,201 条**记录上读出不同的编辑集合。重建从白名单内的既有缓存和已提交的映射参数取回查询顺序，逐行检查标签集合、位图和并列最优集。新置换表覆盖 **15 个分片、832,779 条**真实评估记录，其中 **21,019 条**有多个最优解。原数组、最优值和历史发布文件按原提交保留。 [置换压缩包](evidence/query-order.zip) · [逐分片 SHA-256](evidence/query-order.json)

真实例证来自 `cal-OI-vit-primary.samples.jsonl.gz` 的脱敏键 `44140985364ec8d2ed0b`。查询索引升序为 `[162,176,342,525]`，最优位图为 4。按查询顺序解码的唯一编辑集为 `{162}`，按升序误读会得到 `{176}`。这是发布表示的复现缺口，历史发生率仍按原有最优值和合格标记计算。 [可复核例证](evidence/verification.json)

## 音频与 M5 的公开复核

- **音频。** 用公开边列表重建 29 张图的可达性，核对 87 个图×预算条件和 19,053 条录音组记录的分母、事件、转移及替代路径。7 个原图阳性的唯一最优编辑集均为 Rain 和 Raindrop。共同合格集上的 21 次消失来自同一批 7 个原阳性在三种删边方案中的重复观测。共同合格集新增事件为 0。 [逐条件归档](../QARC-LONG-001/evidence/audio-conditions.csv) · [逐条复核程序](verify_public.py)
- **M5。** 从 756 条图像×合同记录复核 10 组合同。四策略共同保留单元仍为 0，单靠增加标注不能使原指标可估。三种确定策略的交集有 734 个潜在单元，294 个有明确标注，其中 0 个类别×合同目前同时具备正负标签；理想补标下最多 75 个类别×合同可能具备双向支持。这个上界只用于评估另一观察范围的标注潜力。 [M5 掩码归档](../QARC-LONG-001/evidence/m5-masks.csv) · [复算结果](evidence/verification.json)

## 复现

公开复验仅需 Python 3.12 和本仓库，读取既有脱敏记录、置换侧表及公开图定义，无需 NumPy、账户凭证和本地分数。

```powershell
python -I -X utf8 runs/QARC-NEXT-013/verify_public.py
```

每个压缩成员按历史 gzip 解压后的 JSONL 行对齐，一个无符号字节对应一条记录，值域 0–23。它索引 `itertools.permutations(range(4))` 的字典序。对升序查询标签 `a` 应用该置换得到求解顺序，再解析位图 `m`。整数 `m` 的第 `j` 位指示释放子集整数 `j` 是否最优，`j` 的四个位指向求解顺序中的标签。联合不可行时位图为 0；空释放集合可行且最优时位图为 1。逐分片校验绑定原输入文件及行序。公开复验核对编码、统计和音频交叉证据，分数级复验另走本地授权资产。 [解码函数](verify_public.py) · [侧表说明](evidence/query-order.json)

用已有 NEXT-011 环境及授权资产可重建侧表，输出到新目录并比对三个证据文件。

```powershell
$Py = 'E:/QARC-Research-Assets/QARC-NEXT-011/venv/Scripts/python.exe'
$Replay = 'E:/QARC-Research-Assets/QARC-NEXT-013/redo'
& $Py -E -s -B -X utf8 runs/QARC-NEXT-013/reconstruct.py --assets E:/QARC-Research-Assets --out $Replay
& $Py -I -X utf8 runs/QARC-NEXT-013/verify_public.py --evidence $Replay --out "$Replay/verification.json"
```

## 尚待解决

正式 B5 仍需外部独立复核、作者签核和稿件一致性检查。COCO/FSD 的监督校准仍需同范围明确负标注。若继续验证 M5 原全策略性能，先要具备非空共同保留掩码的真实评估队列，随后才能安排盲标。上游 v1 逐样本包仍缺。本轮保持 NEXT-007 冻结和 CASM 只读。 [上轮验收矩阵](../QARC-NEXT-011/A6-release.md) · [空白签核表](../QARC-LONG-001/外部复核签核.md)
