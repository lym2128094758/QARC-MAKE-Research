"""Verify secondary RN50 K via raw-edge global matrix propagation and identify all certain advantages and reversals."""
from pathlib import Path
import sys
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/'QARC-NEXT-045'))
from engine import *
from scipy.special import expit
A=Path('E:/QARC-Research-Assets');B=A/'QARC-044-055';r=R/'QARC-NEXT-050';graphs=load(r/'graphs.json')
out=[];verified=0;flows=collections.defaultdict(list)
for ds,g,key,f,vd,vk,d,k in read(W/'rn-flow.gz'):flows[ds,f].append((key,g,d,k))
names=np.load(A/'public-rebuild-v1/predictions/vit-full/scores.npz')['names']
keys={};nrows=0
for ds,axis in [('oi','old601'),('coco','coco')]:
 ax,e=graphs[axis];z=np.load(B/ds/'rn50/matrix.npz');v=np.load(B/ds/'score/matrix.npz')
 p=load(R/'QARC-NEXT-007B/evidence/rn50-fit-parameters.json') if ds=='coco' else load(R/'QARC-NEXT-006/evidence/rn50-parameters.json')['parameters']['standardized']
 for family,raw in [('own',z),('fixed',v)]:
  flow=flows[ds,family]
  for j in range(0,len(flow),256):
   s=np.rint(expit((z['cos'][j:j+256].astype(float)-p['center'])/p['scale'])*2**40).astype(np.int64)*25
   order=raw['cos'][j:j+256];q=np.lexsort((np.broadcast_to(np.argsort(np.argsort(ax)),order.shape),-order),axis=1)[:,:4]
   i=np.arange(len(q))
   def ok(f):
    lo=np.maximum(s-T,0);hi=np.minimum(s+T,S)
    if f>=0:
     ij=(i[:,None],q);lo[ij]=hi[ij]=s[ij]
     ij=(i,q[:,f]);lo[ij]=0;hi[ij]=S
    for u,w in reversed(e):lo[:,u]=np.maximum(lo[:,u],lo[:,w]-E)
    return (lo<=hi).all(1)
   d=ok(-1);k=d&~np.any([ok(f) for f in range(4)],axis=0)
   for l,(key,g,D,K) in enumerate(flow[j:j+256]):
    iid=z['ids'][j+l];assert key==hashlib.sha256(('NEXT050:'+ds+':'+iid).encode()).hexdigest()[:20]
    assert [d[l],k[l]]==[D,K];verified+=1
    if ds=='oi' and K:keys[iid]=key
vers={}
for name,p in [('V4',A/'public-rebuild-v1/papers/validation-annotations-human-imagelabels-boxable.csv'),('V5',A/'QARC-032-042/private/oi5human.csv'),('V7',A/'QARC-032-042/private/oi7human.csv')]:
 vers[name]={(keys[x['ImageID']],x['LabelName']):int(float(x['Confidence'])) for x in csv.DictReader(p.open()) if x['ImageID'] in keys}
ax,e=graphs['old601'];(a,c,h),_,_=paths(ax,e);reach=set(zip(a,c))
for z in read(W/'rn-events.gz'):
 if z['ds']!='oi':continue
 key=z['key'];q=z['q'];nrows+=1
 for method,m in z['act'].items():
  if method not in ('gap','score','mean2','regret'):continue
  orig=z['act']['exact']
  if m==orig:continue
  res={}
  for version,labels in vers.items():
   y=[labels.get((key,ax[j]),-1) for j in q]
   if version=='V4':assert y==z['y']
   vals=[((m^w).bit_count()-(orig^w).bit_count())/4 for w in range(16) if all(t<0 or t==1-(w>>j&1) for j,t in enumerate(y))]
   res[version]=[y,min(vals),max(vals),any(y[j]==0 and y[l]==1 and (u,v) in reach for j,u in enumerate(q) for l,v in enumerate(q))]
  if any(x[1]>0 or x[2]<0 for x in res.values()):
   out.append(dict(key=key,group=z['group'],family=z['family'],method=method,labels=names[q].tolist(),exact=orig,new=m,versions=res))
dump(W/'rn-cases.json',out)
print('raw rows',verified,'OI events',nrows)
for z in out:
 y,l,u,b=z['versions']['V4']
 if z['group']=='A' and z['method'] in ('score','gap') and (l>0 or u<0):
  print(z['key'],z['family'],z['method'],z['labels'],z['exact'],z['new'],z['versions'])
