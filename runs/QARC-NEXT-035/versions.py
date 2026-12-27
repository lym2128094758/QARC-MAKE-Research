"""Post hoc source sensitivity. Never overwrite V4 or pool positive-only evidence."""
from pathlib import Path
import collections,sys,csv,json,numpy as np
H=Path(__file__).resolve().parent;R=H.parent
for n in ['032','018','034']:sys.path.insert(0,str(R/('QARC-NEXT-'+n)))
from second import rows,raw
from actions import write
from inputs import graph,A,token
rec={(ds,u):r['id'] for (ds,m,b,u),q,r in raw() if ds!='coco'}
cases=collections.defaultdict(list);axes={'old':graph('old601')[0],'common':graph('common')[0]}
for r in rows(R/'QARC-NEXT-034/positions.jsonl.gz'):
 if not r['g'].startswith('coco'):cases[r['g']].append(r)
def table(path):
 a=collections.defaultdict(dict);ids=set(rec.values())
 for r in csv.DictReader(path.open()):
  if r['ImageID'] in ids:a[r['ImageID']][r['LabelName']]=int(float(r['Confidence']))
 return a
P=A/'QARC-032-042/private';v5,v7=[table(P/f'oi{n}human.csv') for n in [5,7]]
chg={};out=[]
for g,group in cases.items():
 ds=g.split('/')[0];ax=axes[ds]
 y=np.array([r['y'] for r in group]);alt=y.copy()
 for i,r in enumerate(group):
  iid=rec[ds,r['u']]
  for j,v in enumerate(r['q']):
   mid=ax[v]
   if y[i,j]<0 or v5[iid].get(mid)!=v7[iid].get(mid) or mid not in v5[iid]:continue
   if v5[iid][mid]!=y[i,j]:
    chg[token('old',iid),mid]=(int(y[i,j]),v5[iid][mid]);alt[i,j]=v5[iid][mid]
 for m in ['violation','lowest','random50','uniform24']:
  dif=np.array([np.array(r['ret']['exact'][0])-np.mean(r['ret'][m],axis=0) for r in group])
  for c in [.5,1,2]:
   def bound(b):return [np.where(b<0,f(-dif,c*dif),np.where(b==1,-dif,c*dif)).mean() for f in (np.minimum,np.maximum)]
   lo,hi=bound(y);l,h=bound(alt)
   out.append(dict(group=g,control=m,c=c,changed=int((y!=alt).sum()),original_low=lo,original_high=hi,source_sensitivity_low=l,source_sensitivity_high=h))
write(H/'version-bounds.csv',out)
print('different observed image-MID pairs',len(chg),'unique images',len({i for i,m in chg}),'changed bounds',sum(abs(v['original_low']-v['source_sensitivity_low'])>1e-12 for v in out),'of',len(out),'MIDs',collections.Counter(m for i,m in chg))
