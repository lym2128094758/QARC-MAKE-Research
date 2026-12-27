"""Reconcile each historical requirement without replacing the prior matrix."""
import csv,collections
from pathlib import Path
H=Path(__file__).resolve().parent;src=H.parent/'QARC-NEXT-032/mainline-acceptance.csv'
old=list(csv.DictReader(src.open(encoding='utf8')))
notes={
'拆分反链控制等式':'原逐束证书仍短缺。046 的反链投影只复核新目标。',
'旧版三类图':'052 为新增队列图，历史撤回质量口径继续待补。',
'冻结图像与分数':'053/retrieval.json 尝试官方历史缩略地址及新增 Git 树。未增加原 SHA 命中。',
'可选顺序自适应查询':'新操作定义在 fdcc1a7 锁定并实跑。保留历史未执行状态列。',
'全策略共同保留F1及宏mAP':'所有合同逐项全策略交集为空。053 不用新动作指标覆盖空分母。',
'撤回后预测及真实标签支持':'048/050-display.csv 复查编辑及阈值，052 核实主差仍有 341 个未知项。',
'Figure 4 撤回质量与覆盖':'新增 052 图与风险界单列。原共同掩码质量无定义。',
'第二真实层级及体检':'053/audio 全空间核验，SONYC 仍为首分片。SINGA:PURA 6544段留一设备主档8/6524，兼容SONYC，不能声称完全独立本体。',
'外部确认及独立签核':'054/audit 双程序与隔离环境均属同机内审，不代签。'}
for r in old:
 k=r['原始要求'];r['032状态']=r['状态']
 r['本轮对照']=notes.get(k,'验收口径未变，沿用该行已列归档证据，未重复运行。' if r['状态']=='PASS' else '范围排除理由未改变，未推进稿件。')
 if k=='可选顺序自适应查询':
  r.update(状态='PASS',方法与配置='追加探索，前16候选按反馈选至8项，k=2/4/8，ε=.1 τ=.2',实际规模及结果='10970自然图，双模型21940条件，OI ViT四查询343与462告警',证据='runs/QARC-NEXT-053/sequential.csv',复核='原边释放穷举与路径约束交叉，reversals.json',缺口与限制='非真实用户交互，不作为主档',后续='053')
with (H/'matrix.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,old[0].keys());w.writeheader();w.writerows(old)
print(len(old),collections.Counter(r['状态'] for r in old))
