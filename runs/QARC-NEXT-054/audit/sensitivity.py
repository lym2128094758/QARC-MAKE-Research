"""Exploratory cross-version check. No decision or queue is refit. Aggregate-only prior-ID check."""
from pathlib import Path
import json,csv,hashlib,gzip,collections as C,itertools,os
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[1];F=R/'QARC-NEXT-050'
A=Path(os.environ.get('QARC_ASSETS','E:/QARC-Research-Assets'))
B=A/'QARC-044-055';P=A/'QARC-032-042/private';U=A/'public-rebuild-v1'
def obj(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(name,items):
 with (H/name).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,list(items[0]));w.writeheader();w.writerows(items)
def overlap():
 history=obj(R/'QARC-NEXT-016/inputs.json')['assets_sha256']
 cur={ds:{g:{v['id'] for v in obj(B/ds/'plan.json') if v['g']==g} for g in ('pilot','A','B')} for ds in ('oi','coco')}
 out=[]
 for k in [n for n in history if n.endswith('scores.npz') and 'audio' not in n]+['public-rebuild-v1/predictions/rn50-full/scores.npz','QARC-NEXT-009/oidv2-old-100-native.npz','QARC-032-042/clip-v2/scores.npz']:
  p=A/k;digest=sha(p)
  if k in history:assert digest==history[k]
  with np.load(p) as z:ids=set(z['ids'].tolist())
  ds='coco' if '007B/' in k or '/coco' in k else 'oi'
  if ds=='coco':ids={str(int(x)) for x in ids}
  out.append(dict(table=k,source=ds,historical_ids=len(ids),frozen_016=k in history,**{g:len(ids&v) for g,v in cur[ds].items()},sha256=digest))
 write('overlap.csv',out)
 print('prior score tables',len(out),'intersections',sum(v[g] for v in out for g in ('pilot','A','B')))
def main(strict=True):
 overlap()
 index={hashlib.sha256(('NEXT050:oi:'+v['id']).encode()).hexdigest()[:20]:v['id'] for v in obj(B/'oi/plan.json')}
 axis=obj(F/'graphs.json')['old601'][0]
 with gzip.open(F/'decisions.gz') as f:cases=[r for r in map(json.loads,f) if r['axis']=='old601']
 ids={index[r['key']] for r in cases}
 sources=[U/'papers/validation-annotations-human-imagelabels-boxable.csv',P/'oi5human.csv',P/'oi7human.csv']
 maps={};info={};summary=[];interesting=[]
 aliases=[]
 for p in (U/'papers/class-descriptions-boxable.csv',P/'oi5names.csv',P/'oi7names.csv'):
  with p.open(encoding='utf-8-sig') as f:aliases.append(dict(csv.reader(f)))
 for tag,p in zip(('V4','V5','V7'),sources):
  cross=C.defaultdict(dict);n=0
  with p.open(encoding='utf-8-sig') as u:
   for r in csv.DictReader(u):
    if r['ImageID'] in ids:
     assert r['Source'] in ('verification','crowdsource-verification')
     y=float(r['Confidence']);assert y in (0,1)
     assert cross[r['ImageID']].setdefault(r['LabelName'],int(y))==int(y)
     n+=1
  info[tag]=dict(sha256=sha(p),linked_rows=n,images=len(cross))
  maps[tag]=cross
  groups=C.defaultdict(list);changed=C.Counter()
  for x in cases:
   iid=index[x['key']];mids=[axis[j] for j in x['q']]
   y=[cross[iid].get(m,-1) for m in mids]
   if tag=='V4':assert y==x['y']
   for i,m in enumerate(mids):
    if y[i]>=0 and len({a.get(m) for a in aliases})!=1:
     changed[m]+=1
     if strict and tag!='V4':y[i]=-1
   known=sum(t>=0 for t in y);flips=sum(j>=0 and i>=0 and i!=j for i,j in zip(x['y'],y))
   truth=list(itertools.product(*[(0,1) if t==-1 else (t,) for t in y]))
   for method,mask in x['act'].items():
    base=x['act']['exact']
    def loss(m,w):return sum(t if m>>j&1 else 1-t for j,t in enumerate(w))/4
    dif=[loss(mask,w)-loss(base,w) for w in truth]
    l,h=min(dif),max(dif)
    groups[x['group'],x['b'],method].append((known,flips,l,h))
    if (h<0 or l>0) and method in ('score','gap','regret'):
     critical=[j for j in range(4) if (mask^base)>>j&1]
     interesting.append(dict(group=x['group'],b=x['b'],version=tag,method=method,key=x['key'],delta=[l,h],changed=[dict(label=aliases[0].get(mids[j]),truth=y[j],withdraw=bool(mask>>j&1)) for j in critical]))
  info[tag]['alias_mismatched_positions']=sum(changed.values())
  for (group,b,method),v in sorted(groups.items()):
   summary.append(dict(group=group,b=b,version=tag,method=method,N=len(v),known=sum(z[0] for z in v),flips=sum(z[1] for z in v),lo=sum(z[2] for z in v)/len(v),hi=sum(z[3] for z in v)/len(v),wins=sum(z[3]<0 for z in v),losses=sum(z[2]>0 for z in v),unidentified=sum(z[3]!=z[2] for z in v)))
 write('label-versions.csv' if strict else 'mid-versions.csv',summary)
 (H/('label-cases.json' if strict else 'mid-cases.json')).write_text(json.dumps(dict(annotations=info,certain=interesting),indent=1)+'\n')
 print(info);print('identified',len(interesting))
if __name__=='__main__':main();main(False)
