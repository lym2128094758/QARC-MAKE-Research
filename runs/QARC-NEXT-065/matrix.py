from pathlib import Path
import csv,collections
H=Path(__file__).resolve().parent
def read(n,f):
 with (H.parent/('QARC-NEXT-%03d'%n)/f).open(encoding='utf-8-sig') as a:return list(csv.DictReader(a))
rows=read(56,'acceptance-baseline.csv')
cases={
'P01':(4,'原边延拓和原程序并算','058/control.json.gz','同 ID 有效10543，不等于原10547','058/verify.py','原逐束输入及顺序','先取原 ViT 矩阵，按八路随机流重放'),
'P02':(2,'分列原汇总与重建，复核66项配对','058/pairs.csv','无历史逐图配对','058/tables.py','原三图输入','由四矩阵重算，或确认分版图'),
'P03':(3,'逐位置跨版本查验和盲核工具回归','059/evidence.csv','直接新票为零','059/test_tool.py','373项独立判断','按分组双盲复核，有争议时另裁'),
'P04':(2,'还原旧图并分离替代掩码','060/quality.csv','替代口径的支持集不同','060/verify.py','原共同域质量曲线','确定替代目标并重新标注图注'),
'P05':(2,'设备聚集复核及独立站点实测','061/avian-summary.json','发布者两列映射，无独立完整本体边表','061/avian_audit.py','第二领域层级准入确认','审查映射、来源隔离和外推范围'),
'B01':(4,'逐字节核对及两模型增量复算','057/inventory.csv','3024项仍缺127项原字节','057/inventory.py','111图及16非图','按063最小清单分级取回'),
'B02':(5,'逐束交集与全排列核验','060/masks.csv','3127行共同域全空','060/verify.py','非空且有标注的共同支持','原定义留空，单列确定策略或成对分析'),
'B03':(4,'空目录重跑、独立环流与篡改测试','062/recheck/receipt.json','本机换环境不能代签','062/replay.py','独立设备与真实外部人员','交付复现包及空白签核表')}
def ref(s):return 'runs/QARC-NEXT-'+s
assert len(rows)==len({r['ID'] for r in rows})==41
assert set(cases)=={r['ID'] for r in rows if r['原状态'] in ('PARTIAL','BLOCKED')}
for r in rows:
 c,a,b,d,e,f,g=cases.get(r['ID'],(0,'核对基线来源与状态，064按组抽验','064/audit.json','沿用历史裁定，非逐项重新实验','064/check.py','无新增条件' if r['原状态']=='PASS' else '原范围不适用','按原验收程序追溯'))
 for fn in (b,e):assert (H.parents[1]/ref(fn)).is_file(),fn
 r.update(截至055=r['原状态'],本轮执行=a,新增证据=ref(b),最终状态=r['原状态'],理由=d,验收脚本=ref(e),未满足条件=f,后续=g,遗留分类=['非八项','已解决','二 替代待确认','三 人工判断','四 原件或外部条件','五 不可估计'][c])
inv=read(57,'inventory.csv')
assert len(inv)==3024 and sum(i['status']=='EXACT_BYTES' for i in inv)==2897
with (H/'final.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print(collections.Counter(r['最终状态'] for r in rows))
