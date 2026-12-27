"""Cross-check direct positive child/negative ancestor without publishing image IDs."""
import csv,gzip,json,sys,collections
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;sys.path.insert(0,str(R/'QARC-NEXT-032'));sys.path.insert(0,str(R/'QARC-NEXT-018'))
from inputs import graph,A,token
from second import raw,rows
P=A/'public-rebuild-v1/papers'
names=dict(csv.reader((P/'class-descriptions-boxable.csv').open()))
ref={(x['dataset'],x['model'],x['delta'],x['u']):x for x in rows(R/'QARC-NEXT-014/evidence/per-contract.jsonl.gz')}
cases={}
for key,q,row in raw():
 ds,m,b,u=key
 if ds=='coco':continue
 ax,edges=graph('common' if ds=='common' else 'old601')
 rr=ref[key];yy=dict(zip(rr['q'],rr['labels']))
 for v in q:
  if yy[v]!=1:continue
  path={v:[v]}
  for a,c in reversed(edges):
   if c in path and a not in path:path[a]=[a]+path[c]
  for i,p in path.items():
   if yy.get(i)==0:
    iid=row['id'];entry=cases.setdefault((iid,ax[i],ax[v]),dict(key=token('old',iid),path=[names[ax[j]] for j in p],groups=[],direct={}))
    entry['groups'].append([ds,m,b])
for src in [P/'validation-annotations-human-imagelabels-boxable.csv',A/'QARC-032-042/private/oi5human.csv',A/'QARC-032-042/private/oi7human.csv']:
 idx=collections.defaultdict(dict);ids=set(x[0] for x in cases)
 for r in csv.DictReader(src.open()):
  if r['ImageID'] in ids:idx[r['ImageID']][r['LabelName']]=float(r['Confidence'])
 for (iid,parent,child),v in cases.items():
  v['direct'][src.name]=[idx[iid].get(parent),idx[iid].get(child)]
  if src.parent==P:assert v['direct'][src.name]==[0,1]
(H/'conflicts.json').write_text(json.dumps(list(cases.values()),indent=1),encoding='utf8');print(len(cases),len(set(k[0] for k in cases)))
