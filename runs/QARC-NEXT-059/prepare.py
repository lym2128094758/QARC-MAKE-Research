"""Administrator setup. Private assets remain on disk, only blinded UI code is distributed."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tasks import *
sys.path.insert(0,str(H/'tool'))
from review import GUIDE
guides=dict(GUIDE);gloss={r['english']:r for r in rows(H/'glossary.csv')}
for label,r in gloss.items():
 par=r['parents'] or '顶层类别';sub='、'.join(r['children'].split(' | ')[:2])
 guides[label]=f"{r['suggested']}。可计入：{r['example']}。不足以确认：{r['nonexample']}。上位：{par}。"+('下位例：'+sub+'。' if sub else '')+'只看到上位特征不足以判定本类。'
jobs=load(D/'ready.json');public=[];ident={}
extra={'animal':'有猫或鸟可计，只有人不计。','food':'苹果可计，盘子不计。','sports':'球拍可计，只有运动员不计。','accessory':'领带可计，只有外套不计。','wall-panel':'明确独立覆面板可计，墙面图案不计。','sports ball':'篮球可计，球形灯不计。','dining table':'明确用餐桌具可计，办公桌不计。','carrot':'胡萝卜切片可计，橙子不计。','oven':'内置烤箱可计，只有炉灶不计。','frisbee':'可投掷飞盘可计，餐碟不计。','Stationary bicycle':'有固定底座的训练车可计，停靠路边的自行车不计。','Organ':'可辨风琴可计，普通钢琴不计。','Lynx':'可辨猞猁可计，家猫不计。','Snowmobile':'雪上机动滑橇可计，普通雪橇不计。','Marine mammal':'海狮可计，鲨鱼不计。'}
for name,x in extra.items():guides[name]+=x+'只看到大类不足以确认具体子类。'
for x in jobs:
 assert x['name'] in guides
 tok=key('059-local-only:'+x['token']);ident[x['token']]=tok
 public.append(dict(token=tok,name=x['name'],dataset='review',u=tok,q=0,direct_label='',**{k:x[k] for k in ('file','sha256','aux','aux_sha','rotation') if k in x}))
assert len(set(ident.values()))==373 and len(set(x['name'] for x in jobs))==153
dump(D/'blind-input.json',dict(tasks=sorted(public,key=lambda r:r['token']),guide={x['name']:guides[x['name']] for x in jobs}))
order=[ident[k] for k in load(B/'active/key.json')];assert len(order)==30
coef=load(D/'coef.json');need=load(R/'QARC-NEXT-052/label-need.json');old=load(R/'QARC-NEXT-049/problem.json')
forms=[]
for g in old['groups']:
 for b in [.25,.5,1,2,4]:
  forms.append(dict(method=g['group'],beta=b,constant=g['pos']+b*g['neg'],scale=4*g['N'],terms={k:[b*v,-v] for k,v in zip(order,g['coeff']) if v}))
for k,row in coef.items():
 s=need['old601/'+k]
 forms.append(dict(method='A/'+k,beta=1,constant=s['known'],scale=4*s['n'],terms={ident[t]:[-v,v] for t,v in row.items()}))
assert len(forms)==53
dump(D/'private-forms.json',forms)
dump(D/'admin-map.json',ident)
print('PASS private setup',len(public),len(forms),len(set(x['name'] for x in public)))