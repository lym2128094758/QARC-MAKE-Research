"""Paired bounds using label status on changed bits only. Do not infer absent from missing."""
from pathlib import Path
import sys,os,collections
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
A=Path(os.getenv('QARC_ASSETS','E:/QARC-Research-Assets'))
graph=load(H/'graphs.json')
ids=np.load(A/'QARC-044-055/oi/oidv2/matrix.npz')['ids'].tolist()
keys={i:hashlib.sha256(('NEXT050:oi:'+i).encode()).hexdigest()[:20] for i in ids}
assert len(keys)==len(set(keys.values()))==9978
vers={};hashes={}
for v,p in [('V4',A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv'),('V5',A/'QARC-032-042/private/oi5human.csv'),('V7',A/'QARC-032-042/private/oi7human.csv')]:
 y={};hashes[v]=sha(p)
 for x in csv.DictReader(p.open()):
  if x['ImageID'] not in keys:continue
  j=(keys[x['ImageID']],x['LabelName']);val=int(float(x['Confidence']))
  assert val in (0,1) and y.setdefault(j,val)==val
 vers[v]=y
names=np.load(A/'public-rebuild-v1/predictions/vit-full/scores.npz')
ax=graph['old601'][0];assert ax==names['mids'].tolist()
name=dict(zip(ax,names['names'].tolist()))
allcases=[];summary=[]
for m in ('oidv2','siglip'):
 base={(r['cal'],r['family']):r for r in csv.DictReader((W/(m+'-bounds.csv')).open()) if r['ds']=='oi' and r['method']=='score'}
 for (cal,fam),row in base.items():
  a,e=graph['common' if m=='oidv2' else 'old601']
  (ii,jj,_),_,_=paths(a,e);reach=set(zip(ii,jj))
  group=[z for z in read(W/(m+'-events.gz')) if z['ds']=='oi' and (z['cal'],z['family'])==(cal,fam)]
  assert len(group)==len({z['key'] for z in group})==int(row['K'])
  for v,ys in vers.items():
   lower=upper=win=loss=bad=ties=0
   for z in group:
    x=z['act']['exact'];b=z['act']['score'];q=z['q'];y=[ys.get((z['key'],a[i]),-1) for i in q]
    if v=='V4':assert z['y']==y
    mask=[i for i in range(4) if (x^b)>>i&1]
    known=sum((1 if b>>i&1 else -1)*(2*y[i]-1) for i in mask if y[i]>=0)
    missing=sum(y[i]<0 for i in mask)
    l,h=(known-missing)/4,(known+missing)/4
    lower+=l;upper+=h;win+=h<0;loss+=l>0;ties+=bool(mask) and l==h==0
    clash=any((s,t) in reach and y[i]==0 and y[j]==1 for i,s in enumerate(q) for j,t in enumerate(q))
    bad+=clash
    if mask:allcases.append(dict(model=m,cal=cal,family=fam,version=v,key=z['key'],names=[name[a[j]] for j in q],changed=mask,y=y,score=b,exact=x,lo=l,hi=h,clash=clash))
   n=len(group)
   if v=='V4':
    assert (win,loss)==(int(row['wins']),int(row['losses']))
    assert abs(float(row['lo'])-lower/n)<1e-12 and abs(float(row['hi'])-upper/n)<1e-12
   summary.append(dict(model=m,cal=cal,family=fam,version=v,n=n,win=win,loss=loss,tie_changed=ties,lo=lower/n,hi=upper/n,contradictions=bad))
write(W/'versions-extra.csv',summary);dump(W/'versions-extra.json',dict(inputs=hashes,records=allcases))
print('PASS',len(summary),len(allcases))
